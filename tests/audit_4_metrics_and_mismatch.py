"""Audit 4: Evaluation Metrics (SPEC §7.3), Clip Split Disjointness, Hardware Mismatch Reality & 4-Min Budget."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch

from common import AuditRunner, MAX_4MIN_STEPS, get_device, try_import


def _yaw_to_quat_wxyz(yaw: np.ndarray) -> np.ndarray:
    half = 0.5 * yaw
    q = np.zeros((len(yaw), 4), dtype=np.float32)
    q[:, 0] = np.cos(half)
    q[:, 3] = np.sin(half)
    return q


def independent_metrics_oracle(
    body_pos_w: np.ndarray,      # (T, 14, 3)
    ref_body_pos_w: np.ndarray,  # (T, 14, 3)
    root_yaw: np.ndarray,        # (T,)
    ref_root_yaw: np.ndarray,    # (T,)
    q: np.ndarray,               # (T, D)
    q_ref: np.ndarray,           # (T, D)
    length_scale_r: float = 1.0,
    pelvis_idx: int = 0,
    ee_indices: Tuple[int, ...] = (6, 7, 12, 13),
) -> Dict[str, float]:
    T, B, _ = body_pos_w.shape
    d_yaw0 = root_yaw[0] - ref_root_yaw[0]
    c0, s0 = math.cos(d_yaw0), math.sin(d_yaw0)
    Rz0 = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]])
    ref_xy0 = np.array([ref_body_pos_w[0, pelvis_idx, 0], ref_body_pos_w[0, pelvis_idx, 1], 0.0])
    rob_xy0 = np.array([body_pos_w[0, pelvis_idx, 0], body_pos_w[0, pelvis_idx, 1], 0.0])
    ref_aligned = np.einsum("ij,tbj->tbi", Rz0, ref_body_pos_w - ref_xy0) + rob_xy0

    global_dists = np.linalg.norm(body_pos_w - ref_aligned, axis=-1)
    g_mpjpe_cm = float(global_dists.mean() * 100.0)
    per_frame_g = global_dists.mean(axis=-1)
    g_mpjpe_p95_cm = float(np.percentile(per_frame_g, 95) * 100.0)
    success = bool(global_dists.max() <= 0.5 * length_scale_r)

    local_err_all = np.zeros((T, B), dtype=np.float64)
    for t in range(T):
        cr, sr = math.cos(-root_yaw[t]), math.sin(-root_yaw[t])
        Rz_r = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        cf, sf = math.cos(-ref_root_yaw[t]), math.sin(-ref_root_yaw[t])
        Rz_f = np.array([[cf, -sf, 0.0], [sf, cf, 0.0], [0.0, 0.0, 1.0]])
        p_loc = (body_pos_w[t] - body_pos_w[t, pelvis_idx]) @ Rz_r.T
        r_loc = (ref_body_pos_w[t] - ref_body_pos_w[t, pelvis_idx]) @ Rz_f.T
        local_err_all[t] = np.linalg.norm(p_loc - r_loc, axis=-1)

    mpjpe_cm = float(local_err_all[:, 1:].mean() * 100.0)  # 13 non-root bodies per SPEC.md §7.3
    ee_err_cm = float(local_err_all[:, list(ee_indices)].mean() * 100.0)
    dq = q - q_ref
    joint_mae_rad = float(np.abs(dq).mean())
    joint_rmse_rad = float(np.sqrt((dq ** 2).mean()))
    root_z_mae_cm = float(np.abs(body_pos_w[:, pelvis_idx, 2] - ref_body_pos_w[:, pelvis_idx, 2]).mean() * 100.0)
    yaw_diff = (root_yaw - (ref_root_yaw + d_yaw0) + math.pi) % (2.0 * math.pi) - math.pi
    root_yaw_mae_deg = float(np.abs(yaw_diff).mean() * 180.0 / math.pi)

    return {
        "success": success,
        "mpjpe_cm": mpjpe_cm,
        "g_mpjpe_cm": g_mpjpe_cm,
        "g_mpjpe_p95_cm": g_mpjpe_p95_cm,
        "joint_mae_rad": joint_mae_rad,
        "joint_rmse_rad": joint_rmse_rad,
        "root_height_mae_cm": root_z_mae_cm,
        "root_yaw_mae_deg": root_yaw_mae_deg,
        "ee_err_cm": ee_err_cm,
    }


def check_metrics_vs_spec_oracle() -> Tuple[str, str, Dict[str, Any]]:
    metrics_mod = try_import("ura.bench.metrics")
    T = 100
    rng = np.random.default_rng(99)

    # Case 1: Pure growing horizontal xy drift (0 -> 0.40 m) with identical local pose & yaw crossing +-pi
    base_local = rng.uniform(-0.4, 0.4, size=(14, 3)).astype(np.float32)
    base_local[0] = 0.0
    ref_yaw = np.linspace(2.8, 3.5, T).astype(np.float32)  # crosses +pi -> -pi
    rob_yaw = ref_yaw + 0.1  # constant +0.1 rad yaw offset at frame 0 (aligned at t=0 -> 0 deg yaw err!)
    # Add small drift after t=0
    rob_yaw_drift = rob_yaw + np.linspace(0.0, 0.05, T).astype(np.float32)

    ref_bp = np.zeros((T, 14, 3), dtype=np.float32)
    rob_bp = np.zeros((T, 14, 3), dtype=np.float32)
    drift_x = np.linspace(0.0, 0.40, T).astype(np.float32)
    for t in range(T):
        cf, sf = math.cos(ref_yaw[t]), math.sin(ref_yaw[t])
        Rf = np.array([[cf, -sf, 0.0], [sf, cf, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        cr, sr = math.cos(rob_yaw_drift[t]), math.sin(rob_yaw_drift[t])
        Rr = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        ref_bp[t] = np.array([0.0, 0.0, 0.9], dtype=np.float32) + base_local @ Rf.T
        rob_bp[t] = np.array([drift_x[t], 0.0, 0.9], dtype=np.float32) + base_local @ Rr.T

    q_ref = rng.uniform(-1.0, 1.0, size=(T, 25)).astype(np.float32)
    q_rob = q_ref + 0.05

    oracle = independent_metrics_oracle(rob_bp, ref_bp, rob_yaw_drift, ref_yaw, q_rob, q_ref, length_scale_r=1.0)
    ep = metrics_mod.compute_episode_metrics(
        clip_id="synth1", suite="test",
        robot_body_pos=torch.tensor(rob_bp),
        ref_body_pos=torch.tensor(ref_bp),
        robot_root_quat=torch.tensor(_yaw_to_quat_wxyz(rob_yaw_drift)),
        ref_root_quat=torch.tensor(_yaw_to_quat_wxyz(ref_yaw)),
        robot_q=torch.tensor(q_rob),
        ref_q=torch.tensor(q_ref),
        alive_mask=torch.ones(T, dtype=torch.bool),
        fell=False,
        length_scale=1.0,
    )

    assert ep.mpjpe_cm < 1e-4, f"Pure global drift should have Local MPJPE ~0, got {ep.mpjpe_cm}"
    assert ep.g_mpjpe_cm > 15.0, f"Pure global drift should have large G-MPJPE, got {ep.g_mpjpe_cm}"
    for k in ("mpjpe_cm", "g_mpjpe_cm", "g_mpjpe_p95_cm", "joint_mae_rad", "joint_rmse_rad", "root_height_mae_cm", "root_yaw_mae_deg", "ee_err_cm"):
        diff = abs(getattr(ep, k) - oracle[k])
        assert diff < 1e-2, f"Metric {k} mismatch: impl={getattr(ep, k):.4f} vs oracle={oracle[k]:.4f}"
    assert ep.success == oracle["success"]

    # Case 2: 0.49m pass vs 0.51m fail boundary test
    bp_pass = ref_bp.copy(); bp_pass[-1, 5, 0] += 0.49
    bp_fail = ref_bp.copy(); bp_fail[-1, 5, 0] += 0.51
    ep_pass = metrics_mod.compute_episode_metrics(
        "pass", "t", torch.tensor(bp_pass), torch.tensor(ref_bp),
        torch.tensor(_yaw_to_quat_wxyz(ref_yaw)), torch.tensor(_yaw_to_quat_wxyz(ref_yaw)),
        torch.tensor(q_ref), torch.tensor(q_ref), torch.ones(T, dtype=torch.bool), fell=False, length_scale=1.0
    )
    ep_fail = metrics_mod.compute_episode_metrics(
        "fail", "t", torch.tensor(bp_fail), torch.tensor(ref_bp),
        torch.tensor(_yaw_to_quat_wxyz(ref_yaw)), torch.tensor(_yaw_to_quat_wxyz(ref_yaw)),
        torch.tensor(q_ref), torch.tensor(q_ref), torch.ones(T, dtype=torch.bool), fell=False, length_scale=1.0
    )
    assert ep_pass.success is True and ep_fail.success is False, f"0.5m threshold failed: pass={ep_pass.success}, fail={ep_fail.success}"

    return "PASS", f"All 9 SPEC §7.3 metrics match independent oracle (<1e-2); +-pi yaw wrap & 0.5m boundary exact", {
        "synth_g_mpjpe_cm": round(ep.g_mpjpe_cm, 2), "synth_yaw_deg": round(ep.root_yaw_mae_deg, 3)
    }


def check_clip_suites_disjoint_and_valid() -> Tuple[str, str, Dict[str, Any]]:
    clips_mod = try_import("ura.bench.clips")
    hd = clips_mod.get_suite_clips("hard_dance")
    ag = clips_mod.get_suite_clips("agile")
    ho = clips_mod.get_suite_clips("held_out")

    assert len(hd) == 5 and len(ag) == 5 and len(ho) == 10, f"Suite sizes: {len(hd)}, {len(ag)}, {len(ho)}"
    core_fns = {c.filename for c in hd + ag}
    ho_fns = {c.filename for c in ho}
    overlap = core_fns & ho_fns
    assert not overlap, f"Train/adapt core clips overlap with held_out: {overlap}"

    for sp in hd + ag + ho:
        rp, rq, q, fps = clips_mod.load_clip_arrays(sp)
        assert abs(fps - 50.0) < 1e-3, f"{sp.clip_id} fps={fps} != 50"
        assert q.shape[0] >= 100 and q.shape[1] == 25, f"{sp.clip_id} bad shape {q.shape}"

    return "PASS", "Hard-Dance(5), Agile(5), Held-Out(10) all valid 50 Hz 25-DoF & strictly disjoint", {}


def check_mismatch_physics_and_degradation_gpu4() -> Tuple[str, str, Dict[str, Any]]:
    env_mod = try_import("ura.bench.mismatch_env")
    clips_mod = try_import("ura.bench.clips")
    base_mod = try_import("ura.bench.baselines")
    dev = str(get_device())

    # 1. Verify internal physical perturbations actually mutated MuJoCo-Warp tensors
    c1 = clips_mod.get_suite_clips("hard_dance")[:1]
    e_nom = env_mod.BlackBoxTargetEnv(c1, profile="nominal", num_envs=1, device=dev)
    e_worn = env_mod.BlackBoxTargetEnv(c1, profile="suite_a_worn", num_envs=1, device=dev)
    e_aged = env_mod.BlackBoxTargetEnv(c1, profile="suite_b_aged", num_envs=1, device=dev)

    # Check 8 hip+knee joints received +2*Kd damping in suite_a_worn
    d_nom = e_nom._sim_env.sim.model.dof_damping[0, 6:].cpu()
    d_worn = e_worn._sim_env.sim.model.dof_damping[0, 6:].cpu()
    f_nom = e_nom._sim_env.sim.model.dof_frictionloss[0, 6:].cpu()
    f_worn = e_worn._sim_env.sim.model.dof_frictionloss[0, 6:].cpu()

    for j in env_mod.HIP_KNEE_8_INDICES:
        kd_nom = float(e_nom.morph.kd_slot[e_nom.morph.native_to_slot[j]].item())
        added = float((d_worn[j] - d_nom[j]).item())
        assert abs(added - 2.0 * kd_nom) < 1e-3, f"Joint {j}: expected +2*Kd={2*kd_nom}, got +{added}"
    for j in env_mod.LOWER_BODY_12_INDICES:
        ratio = float((f_worn[j] / f_nom[j].clamp(min=1e-6)).item())
        assert abs(ratio - 2.5) < 1e-3, f"Joint {j}: expected 2.5x frictionloss, got {ratio:.3f}x"

    # Check suite_b_aged torso +6kg & torque/kp/kd 0.72x
    bid = int(e_aged._sim_env.robot.indexing.body_ids[e_aged._sim_env.robot.body_names.index("waistYaw_link")].item())
    dm = float((e_aged._sim_env.sim.model.body_mass[0, bid] - e_nom._sim_env.sim.model.body_mass[0, bid]).item())
    assert abs(dm - 6.0) < 1e-3, f"suite_b_aged expected +6.0 kg torso payload, got +{dm:.3f} kg"
    kp_ratio = float((e_aged._sim_env.robot.actuators[0].stiffness[0, 0] / e_nom._sim_env.robot.actuators[0].stiffness[0, 0]).item())
    assert abs(kp_ratio - 0.72) < 1e-3, f"suite_b_aged expected 0.72x kp, got {kp_ratio:.3f}x"

    del e_nom, e_worn, e_aged
    torch.cuda.empty_cache()

    # 2. Run Zero-shot 250k policy on Hard-Dance (5 clips) across nominal / suite_a_worn / suite_b_aged
    pi, _ = env_mod.load_partymimic_policy(device=dev)
    hd_clips = clips_mod.get_suite_clips("hard_dance")
    res = {}
    for prof in ("nominal", "suite_a_worn", "suite_b_aged"):
        sm = base_mod.evaluate_policy_on_clips(pi, hd_clips, "hard_dance", profile_name=prof, device=dev)
        res[prof] = {
            "succ": round(sm.success_rate_pct, 1),
            "comp": round(sm.completion_pct, 1),
            "mpjpe": round(sm.mpjpe_cm, 2),
            "g_mpjpe": round(sm.g_mpjpe_cm, 2),
            "jmae": round(sm.joint_mae_rad, 4),
        }

    # Confirm real degradation under mismatch
    assert res["suite_a_worn"]["mpjpe"] > res["nominal"]["mpjpe"] or res["suite_a_worn"]["g_mpjpe"] > res["nominal"]["g_mpjpe"], (
        f"suite_a_worn failed to degrade zero-shot policy! {res}"
    )
    assert res["suite_b_aged"]["g_mpjpe"] > res["nominal"]["g_mpjpe"] or res["suite_b_aged"]["succ"] < res["nominal"]["succ"], (
        f"suite_b_aged failed to degrade zero-shot policy! {res}"
    )
    return "PASS", (
        f"Physics mutations verified; Hard-Dance Zero-shot: "
        f"nom(succ={res['nominal']['succ']}%, G={res['nominal']['g_mpjpe']}cm, L={res['nominal']['mpjpe']}cm) -> "
        f"worn(succ={res['suite_a_worn']['succ']}%, G={res['suite_a_worn']['g_mpjpe']}cm, L={res['suite_a_worn']['mpjpe']}cm) -> "
        f"aged(succ={res['suite_b_aged']['succ']}%, G={res['suite_b_aged']['g_mpjpe']}cm, L={res['suite_b_aged']['mpjpe']}cm)"
    ), res


def check_collector_4min_budget() -> Tuple[str, str, Dict[str, Any]]:
    col_mod = try_import("ura.bench.collector")
    env_mod = try_import("ura.bench.mismatch_env")
    clips_mod = try_import("ura.bench.clips")
    dev = str(get_device())

    assert int(round(4.0 * 60.0 / 0.02)) == MAX_4MIN_STEPS
    pi, _ = env_mod.load_partymimic_policy(device=dev)
    c = clips_mod.get_suite_clips("hard_dance")[:2]
    env = env_mod.BlackBoxTargetEnv(c, profile="suite_a_worn", num_envs=4, device=dev)
    ds = col_mod.collect_blackbox_rollouts(env, lambda h, g: pi(h, g), budget_minutes=0.2, seed=0)
    steps = int(ds["o_t"].shape[0])
    assert steps == 600 and steps <= MAX_4MIN_STEPS, f"Expected 600 steps for 0.2 min, got {steps}"
    del env
    torch.cuda.empty_cache()
    return "PASS", f"Collector exact step budget verified (0.2 min -> {steps} steps @ 50Hz; 4.0 min = {MAX_4MIN_STEPS})", {
        "steps_0p2min": steps
    }


def run() -> Dict[str, Any]:
    runner = AuditRunner("Audit 4: Metrics Formula & Hardware Mismatch Authenticity")
    print(f"\n=== {runner.audit_name} ===")
    runner.run_check("metrics_vs_spec_oracle", check_metrics_vs_spec_oracle)
    runner.run_check("clip_suites_disjoint_and_valid", check_clip_suites_disjoint_and_valid)
    runner.run_check("mismatch_physics_and_degradation_gpu4", check_mismatch_physics_and_degradation_gpu4)
    runner.run_check("collector_4min_budget", check_collector_4min_budget)
    return runner.summary()


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2, ensure_ascii=False))
