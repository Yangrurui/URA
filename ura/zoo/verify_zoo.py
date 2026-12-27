"""Comprehensive CPU verification suite for the 60+ URA Cross-Embodiment Humanoid Zoo.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES="") and verifies for EVERY robot in the zoo:
  (a) MjModel.from_xml_path + MjSpec.from_file compile cleanly (zero multi-joint bodies, 1 freejoint).
  (b) RobotMorphology 722-D kappa_r is finite with no NaN/Inf, and matches ura/morphology.py
      bit-identically (<1e-6) on adam_v2 & unitree_g1.
  (c) DifferentiableFK vs MuJoCo xpos & xquat across 16 random valid poses:
      max position error < 1e-4 m, max quaternion error < 1e-4.
  (d) 50 Hz retargeted LAFAN34 motion + 100-step MuJoCo PD tracking simulation on flat ground:
      100% finite, zero NaN/explosion, bounded joint velocities.

Writes full structured report to /root/autodl-tmp/URA-repro-data/robot_zoo/verify_report.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# CPU-only command. Importing verification helpers must not hide the caller’s GPUs.
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco
import numpy as np
import torch

URA_ROOT = str(Path(__file__).resolve().parents[2])
if URA_ROOT not in sys.path:
    sys.path.insert(0, URA_ROOT)

from ura.interfaces import MORPH_DIM, NUM_TRACKED_BODIES, native_to_canonical
from ura.morphology import build_morphology as build_base_morphology
from ura.zoo.registry import (
    ZOO_DATA_ROOT,
    build_zoo_fk,
    build_zoo_morphology,
    get_robot_entry,
    list_all_robots,
    list_commercial_robots,
    list_eval_robots,
    list_procedural_robots,
    list_train_robots,
)
from ura.zoo.retarget import G1_LAFAN34_NPZ, retarget_clip_to_robot

VERIFY_REPORT_PATH = ZOO_DATA_ROOT / "verify_report.json"


def _load_sample_g1_segment(num_frames: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a 120-frame (2.4s) 50 Hz walking segment from LAFAN34 for PD tracking verification."""
    with np.load(G1_LAFAN34_NPZ, allow_pickle=True) as d:
        start = int(d["clip_starts"][0]) + 50
        qpos = d["qpos"][start:start + num_frames].astype(np.float32)
    g1_morph = build_zoo_morphology("unitree_g1", device="cpu")
    q_slot = native_to_canonical(
        torch.tensor(qpos[:, 7 : 7 + g1_morph.num_native_joints], dtype=torch.float32),
        g1_morph.native_to_slot,
    ).numpy()
    return qpos[:, 0:3], qpos[:, 3:7], q_slot


def verify_one_robot(args: tuple[str, np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
    robot_id, rp_src, rq_src, qs_src = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    entry = get_robot_entry(robot_id)

    # (a) MjModel + MjSpec compile check
    spec = mujoco.MjSpec.from_file(entry.mjcf_path)
    m_spec = spec.compile()
    m = mujoco.MjModel.from_xml_path(entry.mjcf_path)
    assert m.nbody == m_spec.nbody and m.njnt == m_spec.njnt
    assert int(m.body_jntnum.max()) <= 1, f"{robot_id}: multi-joint body"
    n_free = sum(1 for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    assert n_free == 1, f"{robot_id}: expected 1 freejoint, got {n_free}"

    # (b) RobotMorphology & 722-D kappa_r check
    morph = build_zoo_morphology(robot_id, device="cpu")
    assert morph.kappa.shape == (MORPH_DIM,)
    assert torch.isfinite(morph.kappa).all(), f"{robot_id}: non-finite kappa"
    assert torch.isfinite(morph.default_q_slot).all()
    assert int(morph.slot_mask.sum().item()) == morph.num_native_joints

    base_kappa_diff = 0.0
    if robot_id in ("adam_v2", "unitree_g1"):
        base_m = build_base_morphology(robot_id, device="cpu")
        base_kappa_diff = float((morph.kappa - base_m.kappa).abs().max().item())
        assert base_kappa_diff < 1e-6, f"{robot_id}: base kappa mismatch {base_kappa_diff}"

    # (c) DifferentiableFK vs MuJoCo xpos/xquat across 16 random valid poses
    fk = build_zoo_fk(robot_id, device="cpu")
    rng = np.random.default_rng(abs(hash(robot_id)) % (2**31))
    d = mujoco.MjData(m)
    j2id = {m.joint(i).name: i for i in range(m.njnt)}
    free_qadr = next(int(m.jnt_qposadr[i]) for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    tracked_mj_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in morph.tracked_body_names]
    assert len(tracked_mj_ids) == NUM_TRACKED_BODIES and all(b > 0 for b in tracked_mj_ids)

    max_pos_err = 0.0
    max_quat_err = 0.0
    for _ in range(16):
        rp = rng.uniform(-1.5, 1.5, size=(3,)).astype(np.float64)
        rp[2] = float(rng.uniform(0.4, 1.8))
        rq = rng.normal(size=(4,)).astype(np.float64)
        rq /= np.linalg.norm(rq)
        if rq[0] < 0:
            rq = -rq

        d.qpos[free_qadr : free_qadr + 3] = rp
        d.qpos[free_qadr + 3 : free_qadr + 7] = rq
        q_slot_np = np.zeros(31, dtype=np.float32)
        for k, jn in enumerate(morph.native_joint_names):
            s = morph.native_to_slot[k]
            lo = float(morph.q_lo_slot[s])
            hi = float(morph.q_hi_slot[s])
            qv = float(rng.uniform(lo, hi)) if hi > lo else 0.0
            d.qpos[int(m.jnt_qposadr[j2id[jn]])] = qv
            q_slot_np[s] = qv
        mujoco.mj_forward(m, d)

        with torch.no_grad():
            bp, bq, _ = fk(
                torch.tensor(rp, dtype=torch.float32).unsqueeze(0),
                torch.tensor(rq, dtype=torch.float32).unsqueeze(0),
                torch.tensor(q_slot_np, dtype=torch.float32).unsqueeze(0),
            )
        mj_p = d.xpos[tracked_mj_ids]
        mj_q = d.xquat[tracked_mj_ids]
        pos_err = float(np.abs(bp[0].numpy() - mj_p).max())
        # Sign-invariant quaternion error: min(||q - q_ref||, ||q + q_ref||)
        q_pred = bq[0].numpy()
        q_err = float(np.minimum(np.abs(q_pred - mj_q).max(axis=-1), np.abs(q_pred + mj_q).max(axis=-1)).max())
        max_pos_err = max(max_pos_err, pos_err)
        max_quat_err = max(max_quat_err, q_err)

    fk_ok = bool(max_pos_err < 1e-4 and max_quat_err < 1e-4)

    # (d) Retargeted 50 Hz motion + 100-step MuJoCo PD tracking on flat ground
    ret = retarget_clip_to_robot(
        root_pos_src=rp_src,
        root_quat_src=rq_src,
        q_slot_src=qs_src,
        target_robot_id=robot_id,
        src_robot_id="unitree_g1",
        device="cpu",
        compute_fk=True,
    )
    assert torch.isfinite(ret.q_native).all() and torch.isfinite(ret.body_pos_w).all()

    # Build floor-attached sim for 100-step PD rollout (2.0 s @ 50 Hz)
    sim_spec = mujoco.MjSpec.from_file(entry.mjcf_path)
    fl = sim_spec.worldbody.add_geom()
    fl.name = "_verify_floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [20.0, 20.0, 0.1]
    fl.contype = 1
    fl.conaffinity = 1
    fl.friction = [1.0, 0.005, 0.0001]
    if len(sim_spec.actuators) == 0:
        for j in sim_spec.joints:
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            tau = float(entry.nominal_specs[j.name][3])
            act = sim_spec.add_actuator()
            act.name = f"_act_{j.name}"
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.target = j.name
            act.ctrllimited = True
            act.ctrlrange = [-tau, tau]
            act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    ms = sim_spec.compile()
    ms.opt.timestep = 0.005
    ms.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    ds = mujoco.MjData(ms)

    j2id_s = {ms.joint(i).name: i for i in range(ms.njnt)}
    fq_s = next(int(ms.jnt_qposadr[i]) for i in range(ms.njnt) if ms.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    # Apply nominal armature/damping floor matching mjlab
    for jn, sp in entry.nominal_specs.items():
        if jn in j2id_s:
            dadr = int(ms.jnt_dofadr[j2id_s[jn]])
            if ms.dof_armature[dadr] < float(sp[2]):
                ms.dof_armature[dadr] = float(sp[2])
            if ms.dof_damping[dadr] < 0.05 * float(sp[1]):
                ms.dof_damping[dadr] = max(0.05 * float(sp[1]), 0.05)

    # Initialize at frame 0 of retargeted clip
    q_ref_nat = ret.q_native.numpy()
    qd_ref_nat = ret.qd_native.numpy()
    ds.qpos[fq_s : fq_s + 3] = ret.root_pos[0].numpy()
    ds.qpos[fq_s + 3 : fq_s + 7] = ret.root_quat[0].numpy()
    for k, jn in enumerate(morph.native_joint_names):
        jid = j2id_s[jn]
        ds.qpos[int(ms.jnt_qposadr[jid])] = float(q_ref_nat[0, k])
        ds.qvel[int(ms.jnt_dofadr[jid])] = float(qd_ref_nat[0, k])
    mujoco.mj_forward(ms, ds)

    act_map = []
    jn_to_k = {jn: k for k, jn in enumerate(morph.native_joint_names)}
    for ai in range(ms.nu):
        jid = int(ms.actuator_trnid[ai, 0])
        jn = ms.joint(jid).name
        if jn in jn_to_k:
            kp, kd, arm, tau, vel, q0, ascale = entry.nominal_specs[jn]
            act_map.append((ai, jn_to_k[jn], int(ms.jnt_qposadr[jid]), int(ms.jnt_dofadr[jid]), kp, kd, tau))

    pd_finite = True
    max_qvel = 0.0
    max_pos_mag = 0.0
    for step in range(100):
        q_tgt = q_ref_nat[min(step + 1, len(q_ref_nat) - 1)]
        for _ in range(4):
            for ai, k, qadr, dadr, kp, kd, tau in act_map:
                u = kp * (float(q_tgt[k]) - float(ds.qpos[qadr])) - kd * float(ds.qvel[dadr])
                ds.ctrl[ai] = float(np.clip(u, -tau, tau))
            mujoco.mj_step(ms, ds)
            if not (np.isfinite(ds.qpos).all() and np.isfinite(ds.qvel).all()):
                pd_finite = False
                break
            max_qvel = max(max_qvel, float(np.abs(ds.qvel).max()))
            max_pos_mag = max(max_pos_mag, float(np.abs(ds.qpos[fq_s : fq_s + 3]).max()))
        if not pd_finite:
            break

    pd_ok = bool(pd_finite and max_qvel < 250.0 and max_pos_mag < 50.0)
    elapsed = time.perf_counter() - t0
    return {
        "robot_id": robot_id,
        "kind": entry.kind,
        "split": entry.split,
        "num_dof": entry.num_dof,
        "mass": entry.mass,
        "height": entry.nominal_height,
        "base_kappa_diff": base_kappa_diff,
        "fk_max_pos_err_m": max_pos_err,
        "fk_max_quat_err": max_quat_err,
        "fk_ok": fk_ok,
        "pd_100_ok": pd_ok,
        "pd_max_qvel": round(max_qvel, 2),
        "all_ok": bool(fk_ok and pd_ok),
        "elapsed_s": round(elapsed, 3),
    }


def main() -> int:
    t_start = time.perf_counter()
    all_ids = list_all_robots()
    train_ids = list_train_robots()
    eval_ids = list_eval_robots()
    comm_ids = list_commercial_robots()
    proc_ids = list_procedural_robots()

    print(
        f"Verifying {len(all_ids)} zoo robots on CPU "
        f"({len(comm_ids)} commercial + {len(proc_ids)} procedural; "
        f"{len(train_ids)} train + {len(eval_ids)} held-out eval)..."
    )
    rp_src, rq_src, qs_src = _load_sample_g1_segment(120)

    results: list[dict[str, Any]] = []
    n_workers = min(32, os.cpu_count() or 8, len(all_ids))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {ex.submit(verify_one_robot, (rid, rp_src, rq_src, qs_src)): rid for rid in all_ids}
        for fut in as_completed(futs):
            rid = futs[fut]
            try:
                res = fut.result()
                results.append(res)
            except Exception as e:
                results.append({"robot_id": rid, "all_ok": False, "error": str(e)})

    # Restore registry order
    order = {rid: i for i, rid in enumerate(all_ids)}
    results.sort(key=lambda r: order[r["robot_id"]])

    n_pass = sum(1 for r in results if r.get("all_ok", False))
    n_fk = sum(1 for r in results if r.get("fk_ok", False))
    n_pd = sum(1 for r in results if r.get("pd_100_ok", False))
    worst_fk_pos = max(r.get("fk_max_pos_err_m", 0.0) for r in results)
    worst_fk_quat = max(r.get("fk_max_quat_err", 0.0) for r in results)

    for r in results:
        if r.get("all_ok"):
            print(
                f"  [PASS] {r['robot_id']:32s} | {r['kind']:10s} | {r['split']:12s} | "
                f"{r['num_dof']:2d} DoF | {r['mass']:6.2f} kg | {r['height']:.2f} m | "
                f"FK={r['fk_max_pos_err_m']:.2e}m | PD100=OK(qd={r['pd_max_qvel']:.1f})"
            )
        else:
            print(f"  [FAIL] {r['robot_id']:32s} | {r}")

    dofs = [r["num_dof"] for r in results if "num_dof" in r]
    masses = [r["mass"] for r in results if "mass" in r]
    heights = [r["height"] for r in results if "height" in r]
    total_s = time.perf_counter() - t_start

    summary = {
        "total_robots": len(all_ids),
        "num_commercial": len(comm_ids),
        "num_commercial_train": len(list_commercial_robots(split="train")),
        "num_commercial_eval": len(list_commercial_robots(split="heldout_eval")),
        "num_procedural": len(proc_ids),
        "num_train_total": len(train_ids),
        "num_eval_total": len(eval_ids),
        "eval_robot_ids": list(eval_ids),
        "num_pass_all": n_pass,
        "num_pass_fk": n_fk,
        "num_pass_pd100": n_pd,
        "worst_fk_pos_err_m": worst_fk_pos,
        "worst_fk_quat_err": worst_fk_quat,
        "dof_range": [min(dofs), max(dofs)],
        "mass_range_kg": [min(masses), max(masses)],
        "height_range_m": [min(heights), max(heights)],
        "elapsed_s": round(total_s, 2),
        "results": results,
    }
    VERIFY_REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"ZOO VERIFICATION SUMMARY ({total_s:.2f}s on CPU)")
    print(f"  Total: {len(all_ids)} ({len(comm_ids)} commercial + {len(proc_ids)} procedural)")
    print(f"  Split: {len(train_ids)} train + {len(eval_ids)} held-out unseen eval ({list(eval_ids)})")
    print(f"  Spans: DoF {min(dofs)}-{max(dofs)} | Mass {min(masses):.2f}-{max(masses):.2f} kg | Height {min(heights):.2f}-{max(heights):.2f} m")
    print(f"  PASS : {n_pass}/{len(all_ids)} ALL | {n_fk}/{len(all_ids)} FK (<1e-4 m, worst={worst_fk_pos:.2e} m) | {n_pd}/{len(all_ids)} PD-100")
    print(f"  Report: {VERIFY_REPORT_PATH}")
    print("=" * 80)
    return 0 if n_pass == len(all_ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
