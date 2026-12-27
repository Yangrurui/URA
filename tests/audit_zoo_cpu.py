"""Independent CPU-only Audit of ura/zoo/ (68-robot cross-embodiment library).

STRICTLY CPU ONLY (CUDA_VISIBLE_DEVICES="") — never touches GPU 0-5!
"""
from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["VERIFIER_ALLOW_CPU_ONLY"] = "1"

import glob
import sys
from typing import Any, Dict, List, Tuple

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import AuditRunner

EXPECTED_EVAL = {"fourier_n1", "pal_talos"}

# Expected canonical axis direction in world frame at standing q=0 (forward=+X, left=+Y, up=+Z):
# pitch -> +Y (index 1, +1), roll -> +X (index 0, +1), yaw -> +Z (index 2, +1)
SLOT_EXPECTED_AXIS = {}
for s in ("left_hip_pitch", "right_hip_pitch", "left_knee", "right_knee",
          "left_ankle_pitch", "right_ankle_pitch", "waist_pitch", "head_pitch",
          "left_shoulder_pitch", "right_shoulder_pitch", "left_elbow", "right_elbow",
          "left_wrist_pitch", "right_wrist_pitch"):
    SLOT_EXPECTED_AXIS[s] = (1, 1.0)  # +Y
for s in ("left_hip_roll", "right_hip_roll", "left_ankle_roll", "right_ankle_roll",
          "waist_roll", "left_shoulder_roll", "right_shoulder_roll",
          "left_wrist_roll", "right_wrist_roll"):
    SLOT_EXPECTED_AXIS[s] = (0, 1.0)  # +X
for s in ("left_hip_yaw", "right_hip_yaw", "waist_yaw", "head_yaw",
          "left_shoulder_yaw", "right_shoulder_yaw", "left_wrist_yaw", "right_wrist_yaw"):
    SLOT_EXPECTED_AXIS[s] = (2, 1.0)  # +Z


def check_split_and_procedural_lineage() -> Tuple[str, str, Dict[str, Any]]:
    from ura.zoo import (
        get_robot_entry, list_all_robots, list_commercial_robots,
        list_eval_robots, list_procedural_robots, list_train_robots,
    )

    all_r = list_all_robots()
    train_r = list_train_robots()
    eval_r = list_eval_robots()
    comm_r = list_commercial_robots()
    proc_r = list_procedural_robots()

    assert len(train_r) >= 60, f"Expected >=60 train robots, got {len(train_r)}"
    assert set(eval_r) == EXPECTED_EVAL, f"Eval split mismatch: {eval_r} vs {EXPECTED_EVAL}"
    overlap = set(train_r) & set(eval_r)
    assert not overlap, f"Train/Eval overlap detected: {overlap}"
    assert len(train_r) + len(eval_r) == len(all_r)

    leaked_proc = []
    proc_bases = set()
    for rid in proc_r:
        e = get_robot_entry(rid)
        proc_bases.add(e.base_robot_id)
        if e.base_robot_id in EXPECTED_EVAL or "fourier_n1" in rid.lower() or "talos" in rid.lower():
            leaked_proc.append((rid, e.base_robot_id))
        if e.split != "train":
            leaked_proc.append((rid, f"bad_split={e.split}"))
    assert not leaked_proc, f"Procedural variants derived from held-out eval robots: {leaked_proc}"

    return "PASS", (
        f"Total={len(all_r)} (commercial={len(comm_r)}, procedural={len(proc_r)}; "
        f"train={len(train_r)}, eval={sorted(eval_r)}); 0 overlap, 0 held-out lineage leaks"
    ), {
        "total": len(all_r), "train": len(train_r), "eval": sorted(eval_r),
        "commercial": len(comm_r), "procedural": len(proc_r), "unique_proc_bases": len(proc_bases),
    }


def check_retarget_adam_excludes_all_eval_clips() -> Tuple[str, str, Dict[str, Any]]:
    import inspect
    from ura.zoo import retarget as rt_mod
    from ura.train.pretrain_envs import get_excluded_eval_filenames
    from ura.bench.clips import get_suite_clips

    # Verify source calls get_excluded_eval_filenames when exclude_eval=True
    src = inspect.getsource(rt_mod.load_and_retarget_adam_clips)
    assert "get_excluded_eval_filenames" in src, "load_and_retarget_adam_clips does not use get_excluded_eval_filenames!"

    # Verify exact set exclusion against all 4 eval suites
    excluded = get_excluded_eval_filenames()
    all_eval_fns = set()
    for sname in ("hard_dance", "hard_dance_full", "agile", "held_out"):
        for sp in get_suite_clips(sname):
            fn = sp.filename if sp.filename.endswith(".npz") else f"{sp.filename}.npz"
            all_eval_fns.add(fn)
    assert all_eval_fns.issubset(excluded), f"Missing eval filenames from exclusion: {all_eval_fns - excluded}"

    all_files = sorted(glob.glob(os.path.join(rt_mod.ADAM_CLIPS_ROOT, "*.npz")))
    filtered = [f for f in all_files if os.path.basename(f) not in excluded]
    leaked = {os.path.basename(f) for f in filtered} & all_eval_fns
    assert not leaked, f"Eval clips leaked into filtered list: {leaked}"

    # Runtime check: load_and_retarget_adam_clips(exclude_eval=True, max_clips=3) runs cleanly
    rc = rt_mod.load_and_retarget_adam_clips("unitree_h1", max_clips=2, exclude_eval=True, device="cpu")
    assert torch.isfinite(rc.q_slot).all() and torch.isfinite(rc.body_pos_w).all()
    assert rc.body_pos_w.shape[-2:] == (14, 3)

    return "PASS", f"Excluded all {len(all_eval_fns)} eval filenames from {len(all_files)} Adam clips ({len(filtered)} train); runtime retarget OK", {
        "excluded": len(all_eval_fns), "train_clips_available": len(filtered)
    }


def check_all_68_models_kappa_fk_and_axis_signs() -> Tuple[str, str, Dict[str, Any]]:
    from ura.zoo import list_all_robots, get_robot_entry, build_zoo_morphology, build_zoo_fk
    from ura.morphology import build_morphology as build_base_morphology
    from ura.interfaces import native_to_canonical, SLOT_NAMES

    robots = list_all_robots()
    rng = np.random.default_rng(2026)

    max_pos_err_all = 0.0
    max_lv_err_all = 0.0
    worst_robot = ""
    axis_anomalies: List[str] = []
    dofs, masses, heights = [], [], []

    # First verify adam_v2 & unitree_g1 bit-exact match to ura/morphology.py
    for base_rid in ("adam_v2", "unitree_g1"):
        m_zoo = build_zoo_morphology(base_rid, device="cpu")
        m_ref = build_base_morphology(base_rid, device="cpu")
        diff = float((m_zoo.kappa - m_ref.kappa).abs().max().item())
        assert diff == 0.0, f"{base_rid} zoo kappa != base kappa (diff={diff})"

    for rid in robots:
        e = get_robot_entry(rid)
        m = mujoco.MjModel.from_xml_path(e.mjcf_path)
        d = mujoco.MjData(m)

        morph = build_zoo_morphology(rid, device="cpu")
        assert morph.kappa.shape == (722,), f"{rid}: kappa shape {morph.kappa.shape}"
        assert torch.isfinite(morph.kappa).all(), f"{rid}: non-finite kappa!"
        absent = (morph.slot_mask == 0)
        if absent.any():
            assert morph.kappa_slot[absent].abs().max().item() == 0.0, f"{rid}: absent slots non-zero!"

        dofs.append(int(morph.slot_mask.sum().item()))
        masses.append(float(morph.mass))
        heights.append(float(morph.height))

        # Verify world-frame rotation axis sign at standing neutral q=0
        d.qpos[:] = 0.0
        d.qpos[3] = 1.0  # identity root quat wxyz
        mujoco.mj_forward(m, d)
        for k, jn in enumerate(morph.native_joint_names):
            s_idx = morph.native_to_slot[k]
            sname = SLOT_NAMES[s_idx]
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            bid = int(m.jnt_bodyid[jid])
            ax_world = d.xmat[bid].reshape(3, 3) @ m.jnt_axis[jid]
            ax_world = ax_world / max(float(np.linalg.norm(ax_world)), 1e-8)
            exp_dim, exp_sign = SLOT_EXPECTED_AXIS[sname]
            proj = float(ax_world[exp_dim]) * exp_sign
            is_leg_or_waist = s_idx < 15
            if proj < -0.5 or (is_leg_or_waist and proj < 0.7):
                axis_anomalies.append(f"{rid}.{jn}({sname}): world_axis={np.round(ax_world, 2).tolist()} exp_dim={exp_dim}*({exp_sign:+.0f})")

        # Independent DifferentiableFK vs MuJoCo xpos/xquat/mjOBJ_XBODY check (4 random poses per robot)
        fk = build_zoo_fk(rid, device="cpu")
        B = 4
        J = morph.num_native_joints
        rp = rng.uniform(-1.5, 1.5, (B, 3))
        rq = rng.normal(0.0, 1.0, (B, 4)); rq /= np.linalg.norm(rq, axis=-1, keepdims=True)
        rlv = rng.uniform(-1.5, 1.5, (B, 3))
        rav = rng.uniform(-2.0, 2.0, (B, 3))
        qn = rng.uniform(-0.8, 0.8, (B, J))
        qdn = rng.uniform(-2.0, 2.0, (B, J))
        bids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in morph.tracked_body_names]
        assert all(bid >= 0 for bid in bids), f"{rid}: missing tracked body in XML"

        gt_p = np.zeros((B, 14, 3)); gt_lv = np.zeros((B, 14, 3))
        v6 = np.zeros(6)
        for b in range(B):
            d.qpos[:3] = rp[b]; d.qpos[3:7] = rq[b]; d.qpos[7:7 + J] = qn[b]
            R = np.zeros(9); mujoco.mju_quat2Mat(R, rq[b])
            d.qvel[:3] = rlv[b]; d.qvel[3:6] = R.reshape(3, 3).T @ rav[b]; d.qvel[6:6 + J] = qdn[b]
            mujoco.mj_forward(m, d)
            for i, bid in enumerate(bids):
                gt_p[b, i] = d.xpos[bid]
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, bid, v6, 0)
                gt_lv[b, i] = v6[3:]

        p_pred, _, _, lv_pred, _ = fk.forward_with_vel(
            torch.tensor(rp, dtype=torch.float32), torch.tensor(rq, dtype=torch.float32),
            torch.tensor(rlv, dtype=torch.float32), torch.tensor(rav, dtype=torch.float32),
            native_to_canonical(torch.tensor(qn, dtype=torch.float32), morph.native_to_slot),
            native_to_canonical(torch.tensor(qdn, dtype=torch.float32), morph.native_to_slot),
        )
        pos_err = float((p_pred - torch.tensor(gt_p, dtype=torch.float32)).abs().max().item())
        lv_err = float((lv_pred - torch.tensor(gt_lv, dtype=torch.float32)).abs().max().item())
        assert pos_err < 1e-4, f"{rid}: FK pos_err={pos_err} >= 1e-4 m!"
        assert lv_err < 1e-3, f"{rid}: FK lv_err={lv_err} >= 1e-3 m/s!"
        if pos_err > max_pos_err_all:
            max_pos_err_all = pos_err
            worst_robot = rid
        max_lv_err_all = max(max_lv_err_all, lv_err)

    detail = (
        f"68/68 MjModel+kappa+FK PASS (worst pos={max_pos_err_all:.2e}m [{worst_robot}], lv={max_lv_err_all:.2e}m/s); "
        f"DoF {min(dofs)}-{max(dofs)}, mass {min(masses):.1f}-{max(masses):.1f}kg, h {min(heights):.2f}-{max(heights):.2f}m; "
        f"axis_anomalies={len(axis_anomalies)}"
    )
    if axis_anomalies:
        return "FAIL", detail + "\n  Sample anomalies:\n  " + "\n  ".join(axis_anomalies[:12]), {
            "axis_anomalies_count": len(axis_anomalies), "sample_anomalies": axis_anomalies[:15],
            "worst_pos_err": max_pos_err_all
        }
    return "PASS", detail, {
        "robots_verified": len(robots), "worst_pos_err_m": max_pos_err_all, "worst_lv_err": max_lv_err_all,
        "dof_range": [min(dofs), max(dofs)], "mass_range": [round(min(masses), 2), round(max(masses), 2)],
        "height_range": [round(min(heights), 2), round(max(heights), 2)],
    }


def check_retarget_pd_stability_sample() -> Tuple[str, str, Dict[str, Any]]:
    """Spot-check retarget + 100-step MuJoCo CPU PD tracking on diverse commercial + procedural + eval robots."""
    from ura.zoo import list_commercial_robots, list_procedural_robots, load_and_retarget_lafan34, get_robot_entry, build_zoo_morphology

    sample = list(list_commercial_robots()[:8]) + ["fourier_n1", "pal_talos"] + list(list_procedural_robots()[::9])
    # Deduplicate preserving order
    sample = list(dict.fromkeys(sample))

    for rid in sample:
        e = get_robot_entry(rid)
        morph = build_zoo_morphology(rid, device="cpu")
        rc = load_and_retarget_lafan34(rid, max_clips=1, device="cpu", compute_fk=False)
        spec = mujoco.MjSpec.from_file(e.mjcf_path)
        g = spec.worldbody.add_geom()
        g.name = "audit_floor"
        g.type = mujoco.mjtGeom.mjGEOM_PLANE
        g.size = [50, 50, 0.1]
        g.pos = [0, 0, 0]
        m = spec.compile()
        d = mujoco.MjData(m)
        J = morph.num_native_joints

        # Initialize at frame 0
        d.qpos[:3] = rc.root_pos[0].numpy()
        d.qpos[3:7] = rc.root_quat[0].numpy()
        d.qpos[7:7 + J] = rc.q_native[0].numpy()
        mujoco.mj_forward(m, d)

        kp = np.array([float(morph.kp_slot[morph.native_to_slot[k]]) for k in range(J)])
        kd = np.array([float(morph.kd_slot[morph.native_to_slot[k]]) for k in range(J)])
        tlim = np.array([float(morph.torque_limit_slot[morph.native_to_slot[k]]) for k in range(J)])

        n_steps = min(60, rc.q_native.shape[0])
        m.opt.timestep = 0.005
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        arm = np.array([float(morph.armature_slot[morph.native_to_slot[k]]) for k in range(J)])
        m.dof_armature[6:6 + J] = np.maximum(m.dof_armature[6:6 + J], arm)
        for t in range(n_steps):
            q_tgt = rc.q_native[t].numpy()
            for _ in range(4):
                tau = np.clip(kp * (q_tgt - d.qpos[7:7 + J]) - kd * d.qvel[6:6 + J], -tlim, tlim)
                d.qfrc_applied[6:6 + J] = tau
                mujoco.mj_step(m, d)
            assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(), f"{rid}: NaN at step {t}"
            assert abs(float(d.qpos[2])) < 5.0, f"{rid}: exploded z={d.qpos[2]} at step {t}"

    return "PASS", f"Retarget + 60-step (240 substeps) CPU PD tracking finite & stable on {len(sample)} diverse robots", {
        "robots_tested": len(sample)
    }


def main():
    runner = AuditRunner("Zoo Audit (CPU-Only, 0 GPU)")
    print(f"\n=== {runner.audit_name} ===")
    runner.run_check("split_and_procedural_lineage", check_split_and_procedural_lineage)
    runner.run_check("retarget_adam_excludes_all_eval_clips", check_retarget_adam_excludes_all_eval_clips)
    runner.run_check("all_68_models_kappa_fk_and_axis_signs", check_all_68_models_kappa_fk_and_axis_signs)
    runner.run_check("retarget_pd_stability_sample", check_retarget_pd_stability_sample)
    s = runner.summary()
    c = s["counts"]
    print(f"\nZOO AUDIT SUMMARY: PASS={c['PASS']} FAIL={c['FAIL']} SKIP={c['SKIP']}")
    sys.exit(1 if c["FAIL"] > 0 else 0)


if __name__ == "__main__":
    main()
