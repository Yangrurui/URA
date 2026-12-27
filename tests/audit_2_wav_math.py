"""Audit 2: WAV Architecture, 31-Slot/722-D kappa_r, 7x7 Block Mask, Eq. 1/2/3 & TD(lambda) Fidelity."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch

from common import (
    ADAM_V2_ABSENT_SLOTS,
    ADAM_V2_TO_SLOT_IDX,
    AuditRunner,
    CANONICAL_SLOTS,
    EXPECTED_BLOCK_MASK,
    REPO_ROOT,
    get_device,
    try_import,
)


def reference_td_lambda(rewards: torch.Tensor, values: torch.Tensor, v_last: torch.Tensor,
                        dones: torch.Tensor, gamma: float = 0.99, lam: float = 0.95) -> torch.Tensor:
    """Independent ground-truth TD(lambda) return calculator for (T, B) layout."""
    T, B = rewards.shape
    returns = torch.zeros_like(rewards)
    next_ret = v_last
    for t in reversed(range(T)):
        v_next = v_last if t == T - 1 else values[t + 1]
        cont = 1.0 - dones[t]
        next_ret = rewards[t] + gamma * cont * ((1.0 - lam) * v_next + lam * next_ret)
        returns[t] = next_ret
    return returns


def reference_eq1_slot_readout(h_a: torch.Tensor, e_slots: torch.Tensor, mask: torch.Tensor,
                               w_slots: torch.Tensor, b_slots: torch.Tensor,
                               W_mod: torch.Tensor, c_mod: torch.Tensor) -> torch.Tensor:
    """Independent ground-truth Eq. 1 slot-conditioned action readout (SPEC.md §3.3)."""
    D = h_a.shape[-1]
    We = torch.einsum("ij,bsj->bsi", W_mod, e_slots) / float(D)
    w_eff = w_slots.unsqueeze(0) + We
    dot1 = (h_a.unsqueeze(1) * w_eff).sum(dim=-1)
    dot2 = torch.einsum("d,bsd->bs", c_mod, e_slots) / float(D)
    return mask * (dot1 + b_slots.unsqueeze(0) + dot2)


def check_interfaces_31slot_waist_and_state_integration() -> Tuple[str, str, Dict[str, Any]]:
    iface = try_import("ura.interfaces")
    morph_mod = try_import("ura.morphology")
    dev = get_device()

    assert list(iface.SLOT_NAMES) == CANONICAL_SLOTS, f"SLOT_NAMES mismatch: {iface.SLOT_NAMES}"
    m_adam = morph_mod.build_morphology("adam_v2", device=dev)
    m_g1 = morph_mod.build_morphology("unitree_g1", device=dev)

    # Check Adam V2 exact waist mapping: native 12=waistRoll->13, 13=waistPitch->14, 14=waistYaw->12
    assert list(m_adam.native_to_slot) == ADAM_V2_TO_SLOT_IDX, (
        f"Adam V2 native_to_slot mismatch: got {list(m_adam.native_to_slot)} vs expected {ADAM_V2_TO_SLOT_IDX}"
    )
    assert int(m_adam.slot_mask.sum().item()) == 25, f"Adam V2 active slots != 25: {m_adam.slot_mask.sum()}"
    for s in ADAM_V2_ABSENT_SLOTS:
        assert m_adam.slot_mask[s].item() == 0.0, f"Slot {s} should be absent on Adam V2"

    assert int(m_g1.slot_mask.sum().item()) == 29, f"G1 active slots != 29: {m_g1.slot_mask.sum()}"
    assert m_g1.slot_mask[15].item() == 0.0 and m_g1.slot_mask[16].item() == 0.0, "G1 head slots 15,16 must be 0"

    # Sentinel roundtrip test on waist & all 25 joints
    sent = torch.arange(1, 26, dtype=torch.float32, device=dev).unsqueeze(0)
    canon = iface.native_to_canonical(sent, m_adam.native_to_slot)
    assert canon[0, 12].item() == 15.0, f"slot 12 (waist_yaw) expected native idx 14 (val 15), got {canon[0, 12]}"
    assert canon[0, 13].item() == 13.0, f"slot 13 (waist_roll) expected native idx 12 (val 13), got {canon[0, 13]}"
    assert canon[0, 14].item() == 14.0, f"slot 14 (waist_pitch) expected native idx 13 (val 14), got {canon[0, 14]}"
    back = iface.canonical_to_native(canon, m_adam.native_to_slot)
    assert torch.allclose(sent, back, atol=0.0)

    # WAVState delta <-> integrate roundtrip & differentiability
    B = 8
    q0 = torch.randn(B, 31, device=dev) * m_adam.slot_mask
    qd0 = torch.randn(B, 31, device=dev) * m_adam.slot_mask
    p0 = torch.randn(B, 3, device=dev)
    quat0 = iface.quat_normalize(torch.randn(B, 4, device=dev))
    vh0 = torch.randn(B, 3, device=dev)
    wb0 = torch.randn(B, 3, device=dev)
    s0 = iface.WAVState(q0, qd0, p0, quat0, vh0, wb0)

    delta = (torch.randn(B, 74, device=dev) * 0.05).requires_grad_(True)
    s1 = iface.integrate_state(s0, delta, m_adam.slot_mask)
    # Check absent slots zeroed
    for s in ADAM_V2_ABSENT_SLOTS:
        assert s1.q[:, s].abs().max().item() == 0.0 and s1.qd[:, s].abs().max().item() == 0.0
    delta_rec = iface.compute_state_delta(s0, s1, m_adam.slot_mask)
    # Mask absent slots in delta for comparison
    mask74 = torch.ones(74, device=dev)
    mask74[:31] = m_adam.slot_mask
    mask74[31:62] = m_adam.slot_mask
    rt_err = float(((delta * mask74 - delta_rec).abs()).max().item())
    assert rt_err < 1e-5, f"Delta/integrate roundtrip error too high: {rt_err}"

    # Check g_body = -R^T e_z and obs dim = 68, base_state dim = 4
    obs = s1.proprio_obs()
    bs = s1.base_state_token(m_adam.length_scale)
    assert obs.shape == (B, 68) and bs.shape == (B, 4)
    R1 = iface.quat_to_mat(s1.root_quat)
    g_ref = -R1[:, 2, :]
    assert float((obs[:, 65:68] - g_ref).abs().max().item()) < 1e-6

    # Check gradients flow cleanly through integrate_state
    (s1.q.sum() + s1.root_pos.sum() + s1.root_quat.sum()).backward()
    assert delta.grad is not None and torch.isfinite(delta.grad).all() and delta.grad.abs().sum() > 0

    return "PASS", f"31-slot waist mapping exact; delta/integrate roundtrip err={rt_err:.2e}, autograd OK", {
        "roundtrip_err": rt_err
    }


def check_kappa_722d_dimensionless_exact() -> Tuple[str, str, Dict[str, Any]]:
    morph_mod = try_import("ura.morphology")
    dev = get_device()
    g = 9.81

    for rname in ("adam_v2", "unitree_g1"):
        m = morph_mod.build_morphology(rname, device=dev)
        assert m.kappa.shape == (722,), f"{rname}: kappa shape {m.kappa.shape}"
        assert m.kappa_slot.shape == (31, 23) and m.kappa_global.shape == (9,)
        assert torch.isfinite(m.kappa).all(), f"{rname}: non-finite kappa!"

        # Check absent slots strictly zero-filled
        absent = (m.slot_mask == 0)
        assert m.kappa_slot[absent].abs().max().item() == 0.0, f"{rname}: absent slots not zero-filled!"

        # Independently verify dimensionless scaling on active slots (indices 17..21)
        h, mass = m.height, m.mass
        t_scale = math.sqrt(h / g)
        active_idx = m.slot_mask.nonzero(as_tuple=False).flatten().tolist()
        max_f_err = 0.0
        for s in active_idx:
            feat = m.kappa_slot[s].cpu()
            assert feat[0].item() == 1.0
            exp_kp = math.log(max(m.kp_slot[s].item() / (mass * g * h), 1e-8))
            exp_tq = math.log(max(m.torque_limit_slot[s].item() / (mass * g * h), 1e-8))
            exp_kd = math.log(max(m.kd_slot[s].item() / (mass * g * h * t_scale), 1e-8))
            exp_arm = math.log(max(m.armature_slot[s].item() / (mass * h * h), 1e-8))
            exp_vel = math.log(max(m.vel_limit_slot[s].item() * t_scale, 1e-8))
            errs = [
                abs(feat[17].item() - exp_kp),
                abs(feat[18].item() - exp_tq),
                abs(feat[19].item() - exp_kd),
                abs(feat[20].item() - exp_arm),
                abs(feat[21].item() - exp_vel),
            ]
            max_f_err = max(max_f_err, max(errs))
        assert max_f_err < 1e-5, f"{rname}: dimensionless feature formula mismatch max_err={max_f_err}"

        # Check global log(h/h_G1), log(m/m_G1)
        kg = m.kappa_global.cpu()
        assert abs(kg[0].item() - math.log(h / morph_mod.G1_REF_HEIGHT)) < 1e-5
        assert abs(kg[1].item() - math.log(mass / morph_mod.G1_REF_MASS)) < 1e-5

    return "PASS", "Adam V2 & Unitree G1 722-D kappa_r dimensionless formulas verified (<1e-5), absent slots exact 0", {}


def check_wav_params_eq1_and_7x7_mask_zero_leak() -> Tuple[str, str, Dict[str, Any]]:
    wav_mod = try_import("ura.model.wav_transformer")
    morph_mod = try_import("ura.morphology")
    dev = get_device()

    # 1. Exact 7x7 block mask table check
    actual_mask = [list(row) for row in wav_mod.BLOCK_MASK_7X7]
    assert actual_mask == EXPECTED_BLOCK_MASK, f"7x7 block mask mismatch!\nGot: {actual_mask}\nExp: {EXPECTED_BLOCK_MASK}"

    cfg = wav_mod.WAVConfig()
    wav = wav_mod.WAVTransformer(cfg).to(dev)
    wav.eval()
    counts = wav.parameter_counts()
    tot_m = counts["wav_total"] / 1e6
    ctx_m = counts["context"] / 1e6
    wm_m = counts["world_model"] / 1e6
    act_m = counts["action"] / 1e6
    val_m = counts["value"] / 1e6
    assert 13.8 <= tot_m <= 15.2, f"WAV total params {tot_m:.3f}M outside ~14.5M range"
    assert 4.4 <= ctx_m <= 4.9, f"Context params {ctx_m:.3f}M outside ~4.63M range"
    assert 4.0 <= wm_m <= 4.5, f"WM params {wm_m:.3f}M outside ~4.23M range"
    assert 4.4 <= act_m <= 5.0, f"Action params {act_m:.3f}M outside ~4.74M range"
    assert 0.8 <= val_m <= 1.05, f"Value params {val_m:.3f}M outside ~0.9M range"

    # 2. Independent Eq. 1 slot readout verification
    morph = morph_mod.build_morphology("adam_v2", device=dev)
    B = 3
    h_a = torch.randn(B, 256, device=dev)
    e_j, m_mask, _, _ = wav.morph_encoder(morph.kappa.unsqueeze(0).expand(B, -1))
    act_mod = wav.action_head(h_a, e_j, m_mask)
    act_ref = reference_eq1_slot_readout(
        h_a, e_j, m_mask,
        wav.action_head.w_slot, wav.action_head.b_slot,
        wav.action_head.W, wav.action_head.c,
    )
    eq1_err = float((act_mod - act_ref).abs().max().item())
    assert eq1_err < 1e-6, f"Eq. 1 readout mismatch: {eq1_err}"
    for s in ADAM_V2_ABSENT_SLOTS:
        assert act_mod[:, s].abs().max().item() == 0.0, f"Eq. 1 absent slot {s} nonzero!"

    # 3. 7x7 Block Attention Mask: Zero-Leakage Perturbation + Gradient Proof
    torch.manual_seed(42)
    kappa = morph.kappa.unsqueeze(0).expand(B, -1)
    h_old = torch.randn(B, 8, 99, device=dev, requires_grad=True)
    h_rec = torch.randn(B, 10, 99, device=dev, requires_grad=True)
    base_s = torch.randn(B, 4, device=dev, requires_grad=True)
    ref_f = torch.randn(B, 6, 158, device=dev, requires_grad=True)
    act_wm = torch.randn(B, 31, device=dev, requires_grad=True)

    out1 = wav.forward_full(kappa, h_old, h_rec, base_s, ref_f, action_for_wm=act_wm, return_sysid=False)
    # Huge perturbation (+1e5) on H_old, S, Q_s -> action MUST change by EXACTLY 0.0!
    out2 = wav.forward_full(
        kappa,
        h_old + 1e5,
        h_rec,
        base_s + 1e5,
        ref_f,
        action_for_wm=act_wm + 1e5,
        return_sysid=False,
    )
    leak_act_diff = float((out1["action"] - out2["action"]).abs().max().item())
    assert leak_act_diff == 0.0, f"7x7 mask LEAK! Perturbing H_old/S/Q_s changed action by {leak_act_diff}"

    # Reverse check: perturbing R (ref_f) by +1e5 MUST NOT change WM delta (when action_for_wm is fixed)!
    out3 = wav.forward_full(kappa, h_old, h_rec, base_s, ref_f + 1e5, action_for_wm=act_wm, return_sysid=False)
    leak_wm_diff = float((out1["delta"] - out3["delta"]).abs().max().item())
    assert leak_wm_diff == 0.0, f"7x7 mask LEAK! Perturbing R changed WM delta by {leak_wm_diff}"

    # Gradient isolation proof: d(action.sum()) / d(H_old, S, Q_s) MUST be exact 0.0!
    out1["action"].sum().backward()
    g_old = 0.0 if h_old.grad is None else float(h_old.grad.abs().max().item())
    g_s = 0.0 if base_s.grad is None else float(base_s.grad.abs().max().item())
    g_qs = 0.0 if act_wm.grad is None else float(act_wm.grad.abs().max().item())
    g_rec = float(h_rec.grad.abs().max().item())
    g_ref = float(ref_f.grad.abs().max().item())
    assert g_old == 0.0 and g_s == 0.0 and g_qs == 0.0, f"Grad leak into actor: old={g_old}, S={g_s}, Qs={g_qs}"
    assert g_rec > 0.0 and g_ref > 0.0, f"Actor grad vanished on H_recent/R: rec={g_rec}, ref={g_ref}"

    # Minimal deployment graph forward_actor vs forward_full equivalence
    act_deploy = wav.forward_actor(kappa, h_rec.detach(), ref_f.detach())
    deploy_diff = float((act_deploy - out1["action"].detach()).abs().max().item())
    assert deploy_diff < 1e-5, f"Deploy graph vs full mask diff too high: {deploy_diff}"

    # Pass 2 KV-reuse vs full WM pass equivalence + live gradient delta -> action
    act_live = torch.randn(B, 31, device=dev, requires_grad=True)
    wm_step = wav.forward_wm_step(kappa, h_old.detach(), h_rec.detach(), base_s.detach(), act_live)
    out_joint = wav.forward_full(kappa, h_old.detach(), h_rec.detach(), base_s.detach(), ref_f.detach(), action_for_wm=act_live)
    kv_diff = float((wm_step["delta"] - out_joint["delta"]).abs().max().item())
    assert kv_diff < 1e-5, f"KV-reuse vs full pass delta diff too high: {kv_diff}"
    wm_step["delta"].sum().backward()
    assert act_live.grad is not None and torch.isfinite(act_live.grad).all() and act_live.grad.norm().item() > 0

    return "PASS", (
        f"WAV {tot_m:.2f}M (ctx={ctx_m:.2f}M/wm={wm_m:.2f}M/act={act_m:.2f}M/val={val_m:.2f}M); "
        f"Eq1 err={eq1_err:.1e}; 7x7 mask leak=0.0 (fwd & grad); deploy_diff={deploy_diff:.1e}; kv_diff={kv_diff:.1e}"
    ), {
        "param_counts": counts, "eq1_err": eq1_err, "leak_act_diff": leak_act_diff,
        "leak_wm_diff": leak_wm_diff, "deploy_diff": deploy_diff, "kv_diff": kv_diff
    }


def check_rewards_eq3_and_td_lambda() -> Tuple[str, str, Dict[str, Any]]:
    rew_mod = try_import("ura.model.rewards")
    dev = get_device()

    # 1. Verify default RewardConfig matches SPEC.md §3.4 exact weights & scales
    rc = rew_mod.RewardConfig()
    assert rc.w_height == 0.5 and rc.sigma_height == 0.3
    assert rc.w_pos == 1.0 and rc.sigma_pos == 0.3
    assert rc.w_rot == 1.0 and rc.sigma_rot == 0.4
    assert rc.w_linvel == 1.0 and rc.sigma_linvel == 1.0
    assert rc.w_angvel == 1.0 and abs(rc.sigma_angvel - 3.14) < 1e-5
    assert rc.w_survival == 1.0 and rc.w_action_rate == -0.1 and rc.w_joint_limit == -10.0
    assert rc.gamma == 0.99 and rc.td_lambda == 0.95 and rc.term_dist == 0.5

    # 2. Exact tracking check (zero error -> r = 0.5+1+1+1+1+1 = 5.5, d_t << 0.01)
    B, Nb = 4, 14
    bp = torch.randn(B, Nb, 3, device=dev)
    bq = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).view(1, 1, 4).expand(B, Nb, 4).clone()
    bv = torch.randn(B, Nb, 3, device=dev)
    bw = torch.randn(B, Nb, 3, device=dev)
    q = torch.zeros(B, 31, device=dev)
    q_lo = torch.full((1, 31), -1.0, device=dev)
    q_hi = torch.full((1, 31), 1.0, device=dev)
    a = torch.zeros(B, 31, device=dev)
    mask = torch.ones(1, 31, device=dev)

    r_exact, d_exact, _ = rew_mod.compute_tracking_reward_and_done(
        bp, bq, bv, bw, bp, bq, bv, bw, q, q_lo, q_hi, a, a, mask, length_scale=1.0
    )
    assert float((r_exact - 5.5).abs().max().item()) < 1e-4, f"Zero-error reward should be 5.5, got {r_exact}"
    assert float(d_exact.max().item()) < 1e-4, f"Zero-error d_t should be ~0, got {d_exact}"

    # Check 0.5*r threshold midpoint: max_dev == 0.5*r -> d_t == 0.5
    bp_shift = bp.clone()
    bp_shift[:, 0, 0] += 0.5 * 1.2  # length_scale = 1.2 -> threshold = 0.6 m
    _, d_mid, _ = rew_mod.compute_tracking_reward_and_done(
        bp_shift, bq, bv, bw, bp, bq, bv, bw, q, q_lo, q_hi, a, a, mask, length_scale=1.2
    )
    assert float((d_mid - 0.5).abs().max().item()) < 1e-4, f"At 0.5*r deviation, d_t should be 0.5, got {d_mid}"

    # 3. Verify Eq. 3 J and TD(lambda=0.95) against independent ground truth
    T = 32
    rews = torch.randn(T, B, device=dev, requires_grad=True)
    dones = torch.rand(T, B, device=dev) * 0.1
    vals = torch.randn(T, B, device=dev)
    v_last = torch.randn(B, device=dev, requires_grad=True)

    J, c_t, c_T = rew_mod.compute_imagined_return(rews, dones, v_bootstrap=v_last, gamma=0.99)
    # Independent Eq. 3
    c_ref = []
    c_cur = torch.ones(B, device=dev)
    J_ref = torch.zeros(B, device=dev)
    for t in range(T):
        c_ref.append(c_cur)
        J_ref = J_ref + (0.99 ** t) * c_cur * rews[t]
        c_cur = c_cur * (1.0 - dones[t])
    J_ref = J_ref + (0.99 ** T) * c_cur * v_last
    j_err = float((J - J_ref).abs().max().item())
    assert j_err < 1e-5, f"Eq. 3 J mismatch: {j_err}"
    J.sum().backward()
    assert rews.grad is not None and v_last.grad is not None and torch.isfinite(rews.grad).all()

    td_mod = rew_mod.compute_td_lambda_targets(rews.detach(), dones, vals, v_last.detach(), gamma=0.99, td_lambda=0.95)
    td_ref = reference_td_lambda(rews.detach(), vals, v_last.detach(), dones, gamma=0.99, lam=0.95)
    td_err = float((td_mod - td_ref).abs().max().item())
    assert td_err < 1e-5, f"TD(lambda=0.95) mismatch: {td_err}"

    return "PASS", f"All 8 reward weights/scales exact; Eq.3 J err={j_err:.1e}; TD(0.95) err={td_err:.1e}", {
        "j_err": j_err, "td_err": td_err
    }


def check_pretrain_and_adapt_logic_bugs() -> Tuple[str, str, Dict[str, Any]]:
    """Targeted regression audit for subtle training/adaptation bugs found during static code review."""
    issues = []

    # Bug check 1: pretrain_wav.py ring buffer vs resample_nominal_spec() kappa mismatch
    pt_src = (REPO_ROOT / "ura/train/pretrain_wav.py").read_text(encoding="utf-8")
    if "env.resample_nominal_spec()" in pt_src:
        # Check if buffer is cleared/reset or stores per-step kappa
        idx = pt_src.index("env.resample_nominal_spec()")
        snippet = pt_src[idx : idx + 450]
        if "buf.clear" not in snippet and "buf.reset" not in snippet and "buf.size = 0" not in snippet and "self.kappa" not in pt_src[:idx]:
            issues.append(
                "[CRITICAL pretrain_wav.py] resample_nominal_spec() changes env.morph.kappa without clearing GPURingBuffer "
                "(capacity=512); old-spec trajectories remain in buffer and get trained with new kappa_r!"
            )

    # Bug check 2: pretrain_wav.py set_role_trainable outside imag_steps_per_iter loop
    if "for _ in range(cfg.imag_steps_per_iter):" in pt_src:
        idx = pt_src.index("for _ in range(cfg.imag_steps_per_iter):")
        loop_body = pt_src[idx : idx + 4200]
        if "set_role_trainable(context=False, world_model=False, action=True" not in loop_body:
            issues.append(
                "[BUG pretrain_wav.py] wav.set_role_trainable(action=True, value=False) is OUTSIDE "
                "'for _ in range(cfg.imag_steps_per_iter):', while value=True is set INSIDE the loop; "
                "if imag_steps_per_iter > 1, step 2+ will freeze actor and backprop actor loss into value head!"
            )

    # Bug check 3: ura_adapt.py evaluate_policy_on_suite missing clip_end clamp + off-by-1 vs baselines.py
    ad_src = (REPO_ROOT / "ura/adapt/ura_adapt.py").read_text(encoding="utf-8")
    if "def evaluate_policy_on_suite" in ad_src:
        ev_src = ad_src[ad_src.index("def evaluate_policy_on_suite") : ad_src.index("def run_ura_adaptation")]
        if "step_out.frame_idx.unsqueeze(-1) + offsets" in ev_src and "torch.minimum" not in ev_src:
            issues.append(
                "[BUG ura_adapt.py:evaluate_policy_on_suite] `fut = step_out.frame_idx.unsqueeze(-1) + offsets` "
                "is NOT clamped to per-clip `clip_end`, causing ura_actor to read next clip's frames near clip end!"
            )
        if "for t in range(max_len):" in ev_src and "clen - 1" not in ev_src and "clip_lens[ci] - 1" not in ev_src:
            issues.append(
                "[DISCREPANCY ura_adapt.py vs baselines.py] evaluate_policy_on_suite runs `clip_len` frames "
                "while baselines.py::evaluate_policy_on_clips runs `clip_len - 1` frames (off-by-1 protocol mismatch "
                "on the exact same zero-shot policy!)."
            )

    # Bug check 4: ura_adapt.py anchor_imag_start_xy shifts reward ref_next but not ref_w for Value/ura_actor
    if "xy_shift_0 = torch.zeros" in ad_src:
        idx = ad_src.index("xy_shift_0 = torch.zeros")
        seg = ad_src[idx : idx + 1400]
        if 'ref_win_frames["body_pos_w"].view(B, 6, 14, 3),' in seg and "+ xy_shift_0" not in seg[:seg.index("build_history_tokens")]:
            issues.append(
                "[MINOR ura_adapt.py] anchor_imag_start_xy shifts ref_next['body_pos_w'] in reward, "
                "but does NOT shift ref_win_frames['body_pos_w'] in build_ref_window for ValueHead/ura_actor."
            )

    if issues:
        return "FAIL", f"Found {len(issues)} code/protocol defects:\n" + "\n".join(issues), {"issues": issues}
    return "PASS", "All training/adaptation logic checks clean", {}


def run() -> Dict[str, Any]:
    runner = AuditRunner("Audit 2: WAV Architecture & Mathematical Fidelity")
    print(f"\n=== {runner.audit_name} ===")
    runner.run_check("interfaces_31slot_waist_and_state_integration", check_interfaces_31slot_waist_and_state_integration)
    runner.run_check("kappa_722d_dimensionless_exact", check_kappa_722d_dimensionless_exact)
    runner.run_check("wav_params_eq1_and_7x7_mask_zero_leak", check_wav_params_eq1_and_7x7_mask_zero_leak)
    runner.run_check("rewards_eq3_and_td_lambda", check_rewards_eq3_and_td_lambda)
    runner.run_check("pretrain_and_adapt_logic_bugs", check_pretrain_and_adapt_logic_bugs)
    return runner.summary()


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2, ensure_ascii=False))
