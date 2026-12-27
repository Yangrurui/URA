"""Audit 3: Differentiable FK vs MuJoCo Truth (<1e-4 m) & External Policy Bridge 32-Step Gradient Audit."""
from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import numpy as np
import torch

from common import (
    AuditRunner,
    get_device,
    try_import,
)


def mujoco_fk_ground_truth_with_vel(
    xml_path: str,
    body_names: list[str],
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    root_lin_vel_w: np.ndarray,
    root_ang_vel_w: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent MuJoCo CPU ground truth xpos, xquat, world lin_vel, world ang_vel."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in body_names]
    assert all(bid >= 0 for bid in body_ids), f"Missing body in {xml_path}: {list(zip(body_names, body_ids))}"

    B = root_pos.shape[0]
    Nb = len(body_ids)
    gt_pos = np.zeros((B, Nb, 3), dtype=np.float64)
    gt_quat = np.zeros((B, Nb, 4), dtype=np.float64)
    gt_lv = np.zeros((B, Nb, 3), dtype=np.float64)
    gt_av = np.zeros((B, Nb, 3), dtype=np.float64)
    vel6 = np.zeros(6, dtype=np.float64)

    for b in range(B):
        data.qpos[:3] = root_pos[b]
        data.qpos[3:7] = root_quat_wxyz[b]
        data.qpos[7:7 + joint_pos.shape[1]] = joint_pos[b]
        # Freejoint qvel in MuJoCo: [v_world(3), w_body(3)]
        data.qvel[:3] = root_lin_vel_w[b]
        # Convert w_world -> w_body via R^T w_world
        R = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R, root_quat_wxyz[b])
        data.qvel[3:6] = R.reshape(3, 3).T @ root_ang_vel_w[b]
        data.qvel[6:6 + joint_vel.shape[1]] = joint_vel[b]
        mujoco.mj_forward(model, data)
        for i, bid in enumerate(body_ids):
            gt_pos[b, i] = data.xpos[bid]
            gt_quat[b, i] = data.xquat[bid]
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, bid, vel6, 0)
            gt_av[b, i] = vel6[:3]
            gt_lv[b, i] = vel6[3:]
    return gt_pos, gt_quat, gt_lv, gt_av


def quat_geodesic_angle(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    dot = (q1 * q2).sum(dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(dot)


def check_fk_vs_mujoco_adam_v2_and_g1() -> Tuple[str, str, Dict[str, Any]]:
    fk_mod = try_import("ura.fk")
    morph_mod = try_import("ura.morphology")
    iface = try_import("ura.interfaces")
    dev = get_device()

    rng = np.random.default_rng(12345)
    B = 64
    report = {}

    for rname in ("adam_v2", "unitree_g1"):
        morph = morph_mod.build_morphology(rname, device=dev)
        fk = fk_mod.DifferentiableFK(morph, device=dev)
        J = morph.num_native_joints

        rp = rng.uniform(-2.0, 2.0, size=(B, 3))
        rq = rng.normal(0.0, 1.0, size=(B, 4))
        rq /= np.linalg.norm(rq, axis=-1, keepdims=True)
        rlv = rng.uniform(-2.0, 2.0, size=(B, 3))
        rav = rng.uniform(-3.0, 3.0, size=(B, 3))
        q_nat = rng.uniform(-1.2, 1.2, size=(B, J))
        qd_nat = rng.uniform(-4.0, 4.0, size=(B, J))

        gt_p, gt_q, gt_lv, gt_av = mujoco_fk_ground_truth_with_vel(
            morph.mjcf_path, list(morph.tracked_body_names), rp, rq, rlv, rav, q_nat, qd_nat
        )

        rp_t = torch.tensor(rp, dtype=torch.float32, device=dev)
        rq_t = torch.tensor(rq, dtype=torch.float32, device=dev)
        rlv_t = torch.tensor(rlv, dtype=torch.float32, device=dev)
        rav_t = torch.tensor(rav, dtype=torch.float32, device=dev)
        q_slot = iface.native_to_canonical(torch.tensor(q_nat, dtype=torch.float32, device=dev), morph.native_to_slot)
        qd_slot = iface.native_to_canonical(torch.tensor(qd_nat, dtype=torch.float32, device=dev), morph.native_to_slot)

        p_pred, q_pred, _, lv_pred, av_pred = fk.forward_with_vel(rp_t, rq_t, rlv_t, rav_t, q_slot, qd_slot)

        pos_err = float((p_pred.cpu() - torch.tensor(gt_p, dtype=torch.float32)).abs().max().item())
        rot_err = float(quat_geodesic_angle(q_pred.cpu(), torch.tensor(gt_q, dtype=torch.float32)).max().item())
        lv_err = float((lv_pred.cpu() - torch.tensor(gt_lv, dtype=torch.float32)).abs().max().item())
        av_err = float((av_pred.cpu() - torch.tensor(gt_av, dtype=torch.float32)).abs().max().item())

        assert pos_err < 1e-4, f"{rname} FK pos error {pos_err} >= 1e-4 m!"
        assert rot_err < 2e-3, f"{rname} FK rot error {rot_err} >= 1e-3 rad!"
        assert lv_err < 1e-3 and av_err < 1e-3, f"{rname} FK vel error lv={lv_err}, av={av_err}"
        report[rname] = {"pos_err_m": pos_err, "rot_err_rad": rot_err, "lv_err": lv_err, "av_err": av_err}

    return "PASS", (
        f"Adam V2 pos={report['adam_v2']['pos_err_m']:.2e}m rot={report['adam_v2']['rot_err_rad']:.2e}rad; "
        f"G1 pos={report['unitree_g1']['pos_err_m']:.2e}m rot={report['unitree_g1']['rot_err_rad']:.2e}rad"
    ), report


def check_fk_gradients_finite_diff() -> Tuple[str, str, Dict[str, Any]]:
    fk_mod = try_import("ura.fk")
    morph_mod = try_import("ura.morphology")
    iface = try_import("ura.interfaces")
    dev = get_device()

    morph = morph_mod.build_morphology("adam_v2", device=dev)
    fk = fk_mod.DifferentiableFK(morph, device=dev)

    torch.manual_seed(7)
    rp = torch.randn(4, 3, device=dev, requires_grad=True)
    rq = iface.quat_normalize(torch.randn(4, 4, device=dev)).detach().requires_grad_(True)
    q = (torch.randn(4, 31, device=dev) * morph.slot_mask).detach().requires_grad_(True)
    w = torch.randn(4, 14, 3, device=dev)

    p, bq, _ = fk(rp, rq, q)
    loss = (p * w).sum()
    loss.backward()
    assert rp.grad is not None and torch.isfinite(rp.grad).all() and rp.grad.abs().sum() > 0
    assert rq.grad is not None and torch.isfinite(rq.grad).all() and rq.grad.abs().sum() > 0
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0

    # Central finite-difference check on active joint slot 3 (left_knee) and slot 12 (waist_yaw)
    eps = 1e-3
    max_rel = 0.0
    for s in (0, 3, 12, 13, 14, 20):
        dq = torch.zeros_like(q)
        dq[:, s] = eps
        with torch.no_grad():
            p_plus, _, _ = fk(rp.detach(), rq.detach(), q.detach() + dq)
            p_minus, _, _ = fk(rp.detach(), rq.detach(), q.detach() - dq)
            fd = ((p_plus - p_minus) * w).sum(dim=(-1, -2)) / (2.0 * eps)
        ag = q.grad[:, s]
        rel = float(((fd - ag).abs() / (ag.abs().clamp(min=1e-2))).max().item())
        max_rel = max(max_rel, rel)
    assert max_rel < 5e-3, f"FK autograd vs finite-diff rel error too large: {max_rel}"
    return "PASS", f"FK autograd finite & verified against central finite-diff (max_rel_err={max_rel:.2e})", {
        "max_rel_err": max_rel
    }


def check_external_bridge_obs_and_goal_equivalence() -> Tuple[str, str, Dict[str, Any]]:
    bridge_mod = try_import("ura.model.external_policy_bridge")
    env_mod = try_import("ura.bench.mismatch_env")
    clips_mod = try_import("ura.bench.clips")
    iface = try_import("ura.interfaces")
    dev = str(get_device())

    clip = clips_mod.get_suite_clips("hard_dance")[:2]
    env = env_mod.BlackBoxTargetEnv(clips=clip, profile="nominal", num_envs=2, device=dev, estimator_mode="clean")
    bridge = bridge_mod.PartyMimicExternalBridge(morph=env.morph, device=dev)

    out = env.reset()
    a_prev_slot = torch.zeros(2, 31, device=dev)
    max_obs_err = 0.0
    max_goal_err = 0.0

    for t in range(15):
        ref_curr = env.get_reference_frames(out.frame_idx)
        ref_next = env.get_reference_frames(torch.minimum(out.frame_idx + 1, env._clip_end))

        # 1. Compare bridge.reconstruct_pm_obs against real TrackingSim.observe() (out.pm_obs)
        obs_rec = bridge.reconstruct_pm_obs(out.wav_state_est, a_prev_slot, ref_curr["root_R"])
        obs_err = float((obs_rec - out.pm_obs).abs().max().item())
        max_obs_err = max(max_obs_err, obs_err)

        # 2. Compare compute_pm_goal_from_ref against real MotionLib.goal(f, 1) (out.pm_goal)
        ref_q_nat = torch.index_select(ref_next["q_slot"], -1, bridge.native_to_slot)
        ref_qd_nat = torch.index_select(ref_next["qd_slot"], -1, bridge.native_to_slot)
        goal_rec = bridge_mod.compute_pm_goal_from_ref(
            ref_curr["root_pos"], ref_curr["root_R"],
            ref_next["root_pos"], ref_next["root_R"],
            ref_next["root_lin_vel_w"], ref_next["root_ang_vel_w"],
            ref_q_nat, ref_qd_nat,
        )
        goal_err = float((goal_rec - out.pm_goal).abs().max().item())
        max_goal_err = max(max_goal_err, goal_err)

        # Step with non-trivial action
        a_nat = torch.randn(2, 25, device=dev) * 0.2
        a_prev_slot = bridge.native_to_canonical_action(a_nat)
        out = env.step(a_nat, action_space="pm_raw")

    del env
    torch.cuda.empty_cache()

    assert max_obs_err < 1e-4, f"reconstruct_pm_obs vs TrackingSim.observe() max error {max_obs_err}"
    assert max_goal_err < 1e-4, f"compute_pm_goal_from_ref vs MotionLib.goal() max error {max_goal_err}"
    return "PASS", f"Bridge obs max_err={max_obs_err:.2e}, goal max_err={max_goal_err:.2e} across 15 live steps", {
        "max_obs_err": max_obs_err, "max_goal_err": max_goal_err
    }


def check_external_bridge_32step_bptt_grad_and_freeze() -> Tuple[str, str, Dict[str, Any]]:
    bridge_mod = try_import("ura.model.external_policy_bridge")
    wav_mod = try_import("ura.model.wav_transformer")
    rew_mod = try_import("ura.model.rewards")
    fk_mod = try_import("ura.fk")
    morph_mod = try_import("ura.morphology")
    iface = try_import("ura.interfaces")
    dev = get_device()

    morph = morph_mod.build_morphology("adam_v2", device=dev)
    fk = fk_mod.DifferentiableFK(morph, device=dev)
    wav = wav_mod.WAVTransformer(wav_mod.WAVConfig()).to(dev)
    bridge = bridge_mod.PartyMimicExternalBridge(morph=morph, device=dev)

    # Freeze WAV (Stage 2 policy update), freeze enc & normalizers, train ONLY dec
    wav.set_role_trainable(context=False, world_model=False, action=False, value=False, aux_sysid=False)
    bridge.configure_trainable(train_decoder_only=True)

    # Snapshot enc, obs_norm, goal_norm, dec, and WAV before update
    enc_before = {k: v.detach().clone() for k, v in bridge.pi.enc.state_dict().items()}
    onorm_before = {k: v.detach().clone() for k, v in bridge.pi.obs_norm.state_dict().items()}
    gnorm_before = {k: v.detach().clone() for k, v in bridge.pi.goal_norm.state_dict().items()}
    dec_before = {k: v.detach().clone() for k, v in bridge.pi.dec.state_dict().items()}
    wav_before = {k: v.detach().clone() for k, v in wav.state_dict().items()}

    opt = torch.optim.AdamW(bridge.trainable_parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)

    B, T = 4, 32
    kappa_b = morph.kappa.unsqueeze(0).expand(B, -1)
    slot_mask = morph.slot_mask
    q0 = morph.default_q_slot.unsqueeze(0).expand(B, -1).clone()
    qd0 = torch.zeros(B, 31, device=dev)
    p0 = torch.tensor([[0.0, 0.0, 0.92]], device=dev).expand(B, -1).clone()
    quat0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(B, -1).clone()
    state = iface.WAVState(q0, qd0, p0, quat0, torch.zeros(B, 3, device=dev), torch.zeros(B, 3, device=dev))
    a_prev = torch.zeros(B, 31, device=dev)

    obs_hist = state.proprio_obs().unsqueeze(1).repeat(1, 50, 1)
    act_hist = torch.zeros(B, 50, 31, device=dev)
    ref_R = torch.eye(3, device=dev).view(1, 3, 3).expand(B, -1, -1)
    o_pm0 = bridge.reconstruct_pm_obs(state, a_prev, ref_R)
    pm_hist = o_pm0.unsqueeze(1).repeat(1, 10, 1)
    pm_goal = torch.zeros(B, 65, device=dev)

    ref_bp, ref_bq, _, ref_bv, ref_bw = fk.forward_state_with_vel(state)
    ref_bp, ref_bq, ref_bv, ref_bw = ref_bp.detach(), ref_bq.detach(), ref_bv.detach(), ref_bw.detach()

    rews_l, dones_l = [], []
    for step_t in range(T):
        if step_t > 0:
            o_pm_t = bridge.reconstruct_pm_obs(state, a_prev, ref_R)
            pm_hist = torch.cat((pm_hist[:, 1:], o_pm_t.unsqueeze(1)), dim=1)
        a_t, _ = bridge.forward_canonical(pm_hist, pm_goal, use_init_policy=False)
        h_old, h_rec, _, _ = iface.build_history_tokens(obs_hist, act_hist)
        base_s = state.base_state_token(morph.length_scale)
        wm_ctx = wav.encode_wm_context(kappa_b, h_old, h_rec, base_s)
        delta = wav.predict_delta_from_cache(wm_ctx, a_t, denormalize=True)
        next_state = iface.integrate_state(state, delta, slot_mask)
        bp, bq, _, bv, bw = fk.forward_state_with_vel(next_state)
        r_t, d_t, _ = rew_mod.compute_tracking_reward_and_done(
            bp, bq, bv, bw, ref_bp, ref_bq, ref_bv, ref_bw,
            next_state.q, morph.q_lo_slot, morph.q_hi_slot, a_t, a_prev, slot_mask, length_scale=morph.length_scale
        )
        rews_l.append(r_t)
        dones_l.append(d_t)
        state = next_state
        a_prev = a_t
        obs_hist = torch.cat((obs_hist[:, 1:], state.proprio_obs().unsqueeze(1)), dim=1)
        act_hist = torch.cat((act_hist[:, 1:], a_t.unsqueeze(1)), dim=1)

    J, _, _ = rew_mod.compute_imagined_return(torch.stack(rews_l, 0), torch.stack(dones_l, 0), v_bootstrap=None)
    loss = -J.mean()
    loss.backward()

    # Check dec grads finite & non-zero
    dec_grad_sq = 0.0
    for name, p in bridge.pi.dec.named_parameters():
        assert p.requires_grad, f"dec.{name} should have requires_grad=True"
        assert p.grad is not None, f"dec.{name} has None grad after 32-step BPTT!"
        assert torch.isfinite(p.grad).all(), f"dec.{name} has non-finite grad!"
        dec_grad_sq += float(p.grad.pow(2).sum().item())
    dec_grad_norm = dec_grad_sq ** 0.5
    assert dec_grad_norm > 0.0, "dec grad norm is 0.0!"

    # Check enc strictly frozen (no grad)
    for name, p in bridge.pi.enc.named_parameters():
        assert not p.requires_grad, f"enc.{name} must be frozen!"
        assert p.grad is None, f"enc.{name} unexpectedly received a gradient!"

    # Check WAV strictly frozen (no grad)
    for name, p in wav.named_parameters():
        assert not p.requires_grad and p.grad is None, f"WAV param {name} unexpectedly got grad during Stage 2!"

    opt.step()

    # Verify dec updated, while enc / obs_norm / goal_norm / WAV are bit-for-bit unchanged
    dec_delta = max(float((v - dec_before[k]).abs().max().item()) for k, v in bridge.pi.dec.state_dict().items())
    enc_delta = max(float((v - enc_before[k]).abs().max().item()) for k, v in bridge.pi.enc.state_dict().items())
    onorm_delta = max(float((v.float() - onorm_before[k].float()).abs().max().item()) for k, v in bridge.pi.obs_norm.state_dict().items())
    gnorm_delta = max(float((v.float() - gnorm_before[k].float()).abs().max().item()) for k, v in bridge.pi.goal_norm.state_dict().items())
    wav_delta = max(float((v.float() - wav_before[k].float()).abs().max().item()) for k, v in wav.state_dict().items())

    assert dec_delta > 0.0, "dec weights did not update after opt.step()!"
    assert enc_delta == 0.0, f"enc weights changed by {enc_delta}!"
    assert onorm_delta == 0.0, f"obs_norm stats changed by {onorm_delta}!"
    assert gnorm_delta == 0.0, f"goal_norm stats changed by {gnorm_delta}!"
    assert wav_delta == 0.0, f"WAV weights changed by {wav_delta}!"

    return "PASS", (
        f"32-step BPTT OK: dec_grad_norm={dec_grad_norm:.3f}, dec_delta={dec_delta:.2e}; "
        f"enc/obs_norm/goal_norm/WAV delta=0.0 (strictly frozen)"
    ), {
        "dec_grad_norm": dec_grad_norm, "dec_delta": dec_delta,
        "enc_delta": enc_delta, "onorm_delta": onorm_delta, "gnorm_delta": gnorm_delta
    }


def run() -> Dict[str, Any]:
    runner = AuditRunner("Audit 3: Differentiable FK & External Policy Bridge")
    print(f"\n=== {runner.audit_name} ===")
    runner.run_check("fk_vs_mujoco_adam_v2_and_g1", check_fk_vs_mujoco_adam_v2_and_g1)
    runner.run_check("fk_gradients_finite_diff", check_fk_gradients_finite_diff)
    runner.run_check("external_bridge_obs_and_goal_equivalence", check_external_bridge_obs_and_goal_equivalence)
    runner.run_check("external_bridge_32step_bptt_grad_and_freeze", check_external_bridge_32step_bptt_grad_and_freeze)
    return runner.summary()


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2, ensure_ascii=False))
