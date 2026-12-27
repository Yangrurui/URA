"""Minute-scale two-stage URA real-world / black-box adaptation engine.

Implements SPEC.md Sections 4-6 strictly privilege-free:
- Strict step budget (default 4.0 min = 12,000 steps @ 50 Hz)
- ZERO access to hidden simulator physics parameters or xi; aux SysID decoder NEVER invoked (beta=0)
- Stage 1: World-Model Calibration (20 steps/round @ LR 4.8e-5, k=8 open-loop, beta=0;
           known robot freezes Context 4.63M & trains WM 4.23M only; unseen robot unfreezes Context)
- Stage 2: Differentiable Imagination Policy & Critic Update (30 steps/round @ Actor 2.4e-5,
           Critic 4.8e-5, T=32 BPTT initialized EXCLUSIVELY from target-visited states,
           gamma=0.99, TD(lambda=0.95), optional TD3+BC anchor toward pi_init for generalists)
- Full ablation switches: ura_cross | ura_single | scratch_wm | frozen_wm | no_value
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ura.bench.clips import ClipSpec, get_suite_clips
from ura.bench.metrics import (
    EpisodeMetrics,
    SuiteMetrics,
    aggregate_suite_metrics,
    compute_episode_metrics,
)
from ura.bench.mismatch_env import BlackBoxStepOutput, BlackBoxTargetEnv
from ura.fk import DifferentiableFK
from ura.interfaces import (
    BASE_STATE_DIM,
    DELTA_DIM,
    NUM_SLOTS,
    OBS_DIM,
    STATE_VEC_DIM,
    WAVState,
    build_history_tokens,
    compute_state_delta,
    integrate_state,
    sample_ref_offsets,
)
from ura.model import (
    DEFAULT_ADAM_V2_CKPT,
    PartyMimicExternalBridge,
    RewardConfig,
    WAVConfig,
    WAVTransformer,
    compute_imagined_return,
    compute_pm_goal_from_ref,
    compute_td_lambda_targets,
    compute_tracking_reward_and_done,
)
from ura.train.pretrain_envs import build_ref_window


@dataclass
class AdaptConfig:
    mode: str = "ura_cross"             # ura_cross | ura_single | scratch_wm | frozen_wm | no_value
    policy_type: str = "external_pm"    # external_pm | ura_actor
    suite: str = "suite_a_worn"         # nominal | suite_a_worn | suite_b_aged
    estimator_mode: str = "clean"       # clean | low | high
    adapt_clips_suite: str = "hard_dance"   # suite name or clip_id for target collection
    eval_suites: Tuple[str, ...] = ("hard_dance", "held_out")
    specialist_clip_id: Optional[str] = None  # if set, adapt & eval specifically on this single clip
    budget_min: float = 4.0             # 4.0 min = 12,000 steps @ 50 Hz
    num_rounds: int = 4                 # 4 rounds x 1 min online closed loop
    collect_num_envs: int = 10          # parallel envs for fast target rollout collection
    collect_expl_noise: float = 0.0     # optional exploration noise std (rad) during collection
    wm_steps_per_round: int = 20        # SPEC.md §5.2: 20 steps/round
    scratch_wm_steps_per_round: int = 80
    policy_steps_per_round: int = 30    # SPEC.md §6.3: 30 steps/round
    wm_batch_size: int = 64
    imag_batch_size: int = 32
    wm_horizon: int = 8                 # k = 8 open-loop
    imag_horizon: int = 32              # T = 32 BPTT
    lr_wm: float = 4.8e-5               # 0.03 * 1.6e-3
    lr_actor: float = 2.4e-5            # 0.03 * 8e-4
    lr_critic: float = 4.8e-5           # 0.03 * 1.6e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    adapt_context: bool = False         # False on known robot (freeze 4.63M ctx, train 4.23M wm)
    alpha_bc: float = 0.5               # TD3+BC anchor (>0 for generalist, 0.0 for specialist dance)
    reference_forcing: str = "none"     # none | xy | xyz
    anchor_imag_start_xy: bool = True   # align ref xy at imagination t=0 only (still penalizes drift over t=1..31)
    imag_action_noise: float = 0.02     # small imagination regularization noise
    imag_height_noise: float = 0.01
    imag_vel_noise: float = 0.05
    sigma_pos: float = 0.3              # reward pos kernel width (0.15 for fine specialist)
    sigma_rot: float = 0.4              # reward rot kernel width (0.20 for fine specialist)
    use_bf16: bool = True
    wav_ckpt: Optional[str] = None
    pm_ckpt: str = DEFAULT_ADAM_V2_CKPT
    seed: int = 0
    device: str = "cuda:0"
    save_dir: str = "/root/autodl-tmp/URA-repro-data/adapt_runs/default"

    @property
    def max_target_steps(self) -> int:
        return int(round(self.budget_min * 60.0 * 50.0))


class TargetEpisodeBuffer:
    """Privilege-free episode buffer storing logged target-robot trajectories.

    Left-pads episode starts when sampling 50-step histories so even short episodes (e.g.
    early falls at step 25 on aged hardware) contribute valid transitions without crashes.
    """

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.episodes: List[Dict[str, torch.Tensor]] = []
        self.total_steps: int = 0

    def add_episode(
        self,
        state_vecs: torch.Tensor,      # (L, 75)
        obs: torch.Tensor,             # (L, 68)
        base_states: torch.Tensor,     # (L, 4)
        a_prevs: torch.Tensor,         # (L, 31)
        actions: torch.Tensor,         # (L, 31)
        pm_obs: torch.Tensor,          # (L, 87)
        frame_idxs: torch.Tensor,      # (L,) long
        clip_ids: torch.Tensor,        # (L,) long
    ) -> None:
        L = int(state_vecs.shape[0])
        if L < 2:
            return
        self.episodes.append(
            {
                "state_vec": state_vecs.detach().to(self.device),
                "obs": obs.detach().to(self.device),
                "base_state": base_states.detach().to(self.device),
                "a_prev": a_prevs.detach().to(self.device),
                "action": actions.detach().to(self.device),
                "pm_obs": pm_obs.detach().to(self.device),
                "frame_idx": frame_idxs.detach().to(self.device),
                "clip_id": clip_ids.detach().to(self.device),
            }
        )
        self.total_steps += L

    def _valid_episodes(self, min_len: int) -> List[int]:
        return [i for i, ep in enumerate(self.episodes) if ep["state_vec"].shape[0] >= min_len]

    @torch.no_grad()
    def sample_wm_windows(
        self, batch_size: int, k_steps: int = 8, hist_len: int = 50
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Sample (B,) windows for k-step open-loop WM calibration (left-padded if t < 49)."""
        valid = self._valid_episodes(k_steps + 2)
        if not valid:
            return None
        dev = self.device
        # Weight episodes proportionally to usable transition count
        weights = torch.tensor(
            [self.episodes[i]["state_vec"].shape[0] - k_steps - 1 for i in valid],
            dtype=torch.float32,
            device=dev,
        )
        ep_picks = torch.multinomial(weights, batch_size, replacement=True).tolist()

        obs_h_l, act_h_l, s0_l, s_fut_l, a_fut_l = [], [], [], [], []
        for idx_in_valid in ep_picks:
            ep = self.episodes[valid[idx_in_valid]]
            L = ep["state_vec"].shape[0]
            t0 = int(torch.randint(0, L - k_steps, (1,)).item())
            # Build left-padded 50-step history ending at t0
            h_idx = torch.arange(t0 - hist_len + 1, t0 + 1, device=dev).clamp(min=0)
            obs_h_l.append(ep["obs"][h_idx])
            act_h_l.append(ep["a_prev"][h_idx])
            s0_l.append(ep["state_vec"][t0])
            s_fut_l.append(ep["state_vec"][t0 + 1 : t0 + k_steps + 1])
            a_fut_l.append(ep["action"][t0 : t0 + k_steps])

        return {
            "obs_hist": torch.stack(obs_h_l, dim=0),     # (B, 50, 68)
            "act_hist": torch.stack(act_h_l, dim=0),     # (B, 50, 31)
            "state_0": torch.stack(s0_l, dim=0),         # (B, 75)
            "state_fut": torch.stack(s_fut_l, dim=0),    # (B, k, 75)
            "action_fut": torch.stack(a_fut_l, dim=0),   # (B, k, 31)
        }

    @torch.no_grad()
    def sample_imag_starts(
        self, batch_size: int, hist_len: int = 50, pm_hist_len: int = 10
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Sample (B,) imagination start states exclusively from target-robot visited states."""
        valid = self._valid_episodes(2)
        if not valid:
            return None
        dev = self.device
        weights = torch.tensor(
            [self.episodes[i]["state_vec"].shape[0] - 1 for i in valid],
            dtype=torch.float32,
            device=dev,
        )
        ep_picks = torch.multinomial(weights, batch_size, replacement=True).tolist()

        obs_h_l, act_h_l, pm_h_l, s0_l, ap0_l, f0_l, c0_l = [], [], [], [], [], [], []
        for idx_in_valid in ep_picks:
            ep = self.episodes[valid[idx_in_valid]]
            L = ep["state_vec"].shape[0]
            t0 = int(torch.randint(0, L - 1, (1,)).item())
            h_idx = torch.arange(t0 - hist_len + 1, t0 + 1, device=dev).clamp(min=0)
            pm_idx = torch.arange(t0 - pm_hist_len + 1, t0 + 1, device=dev).clamp(min=0)
            obs_h_l.append(ep["obs"][h_idx])
            act_h_l.append(ep["a_prev"][h_idx])
            pm_h_l.append(ep["pm_obs"][pm_idx])
            s0_l.append(ep["state_vec"][t0])
            ap0_l.append(ep["a_prev"][t0])
            f0_l.append(ep["frame_idx"][t0])
            c0_l.append(ep["clip_id"][t0])

        return {
            "obs_hist": torch.stack(obs_h_l, dim=0),     # (B, 50, 68)
            "act_hist": torch.stack(act_h_l, dim=0),     # (B, 50, 31)
            "pm_obs_hist": torch.stack(pm_h_l, dim=0),   # (B, 10, 87)
            "state_0": torch.stack(s0_l, dim=0),         # (B, 75)
            "a_prev_0": torch.stack(ap0_l, dim=0),       # (B, 31)
            "frame_idx": torch.stack(f0_l, dim=0),       # (B,)
            "clip_id": torch.stack(c0_l, dim=0),         # (B,)
        }

    @torch.no_grad()
    def compute_delta_stats(self, slot_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute empirical 1-step delta mean/std directly from target buffer (used for scratch_wm)."""
        deltas = []
        for ep in self.episodes:
            sv = ep["state_vec"]
            if sv.shape[0] < 2:
                continue
            s0 = WAVState.unpack_vector(sv[:-1])
            s1 = WAVState.unpack_vector(sv[1:])
            deltas.append(compute_state_delta(s0, s1, slot_mask))
        all_d = torch.cat(deltas, dim=0)
        mean = all_d.mean(dim=0)
        std = all_d.std(dim=0, unbiased=False).clamp(min=0.02)
        return mean, std


def _calibrate_wm_on_target(
    wav: WAVTransformer,
    opt_wm: torch.optim.Optimizer,
    buf: TargetEpisodeBuffer,
    kappa_r: torch.Tensor,
    slot_mask: torch.Tensor,
    length_scale: float,
    num_steps: int,
    batch_size: int,
    k_steps: int,
    grad_clip: float,
    use_bf16: bool,
) -> Dict[str, float]:
    """Stage 1: Calibrate WAV World-Model on logged target transitions (beta=0, NO aux SysID)."""
    if num_steps <= 0:
        return {"wm_cal_loss": 0.0, "wm_cal_steps": 0}

    device = kappa_r.device
    delta_scale = wav.delta_std.clamp(min=1e-2).detach()
    active_mask_74 = torch.ones(DELTA_DIM, device=device)
    active_mask_74[:NUM_SLOTS] = slot_mask
    active_mask_74[NUM_SLOTS : 2 * NUM_SLOTS] = slot_mask
    denom_74 = active_mask_74.sum().clamp(min=1.0)

    losses = []
    for _ in range(num_steps):
        win = buf.sample_wm_windows(batch_size=batch_size, k_steps=k_steps, hist_len=50)
        if win is None:
            break
        B = win["state_0"].shape[0]
        obs_hist = win["obs_hist"]
        act_hist = win["act_hist"]
        state_hat = WAVState.unpack_vector(win["state_0"])
        kappa_b = kappa_r.unsqueeze(0).expand(B, -1)

        opt_wm.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)

        for j in range(k_steps):
            a_j = win["action_fut"][:, j, :]
            s_true_next = WAVState.unpack_vector(win["state_fut"][:, j, :])
            h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)
            base_s = state_hat.base_state_token(length_scale)

            # Strictly return_sysid=False (beta=0): auxiliary SysID head is NEVER called!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                wm_out = wav.forward_wm_step(
                    kappa_b, h_old, h_rec, base_s, a_j, denormalize=True, return_sysid=False
                )
            state_next_hat = integrate_state(state_hat, wm_out["delta"].float(), slot_mask)
            err_74 = compute_state_delta(s_true_next, state_next_hat, slot_mask)
            err_scaled = err_74.clone()
            err_scaled[:, 62:65] = err_scaled[:, 62:65] / length_scale
            err_scaled[:, 68:71] = err_scaled[:, 68:71] / length_scale
            norm_err = err_scaled / delta_scale.unsqueeze(0)
            step_loss = ((norm_err * norm_err) * active_mask_74.unsqueeze(0)).sum(dim=-1).mean() / denom_74
            total_loss = total_loss + step_loss

            state_hat = state_next_hat
            obs_hist = torch.cat((obs_hist[:, 1:], state_hat.proprio_obs().unsqueeze(1)), dim=1)
            act_hist = torch.cat((act_hist[:, 1:], a_j.unsqueeze(1)), dim=1)

        loss = total_loss / float(k_steps)
        loss.backward()
        trainable_wm = [p for p in wav.parameters() if p.requires_grad and p.grad is not None]
        torch.nn.utils.clip_grad_norm_(trainable_wm, grad_clip)
        opt_wm.step()
        losses.append(float(loss.detach().item()))

    return {
        "wm_cal_loss": sum(losses) / max(len(losses), 1),
        "wm_cal_steps": len(losses),
    }


@torch.no_grad()
def _eval_target_wm_nse(
    wav: WAVTransformer,
    buf: TargetEpisodeBuffer,
    kappa_r: torch.Tensor,
    slot_mask: torch.Tensor,
    length_scale: float,
    horizons: Tuple[int, ...] = (8, 32),
    batch_size: int = 64,
    use_bf16: bool = True,
) -> Dict[str, float]:
    max_h = max(horizons)
    win = buf.sample_wm_windows(batch_size=batch_size, k_steps=max_h, hist_len=50)
    if win is None:
        return {f"target_nse_{h}": float("nan") for h in horizons}
    B = win["state_0"].shape[0]
    obs_hist = win["obs_hist"]
    act_hist = win["act_hist"]
    state_hat = WAVState.unpack_vector(win["state_0"])
    kappa_b = kappa_r.unsqueeze(0).expand(B, -1)

    res: Dict[str, float] = {}
    for j in range(max_h):
        a_j = win["action_fut"][:, j, :]
        h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)
        base_s = state_hat.base_state_token(length_scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            wm_out = wav.forward_wm_step(
                kappa_b, h_old, h_rec, base_s, a_j, denormalize=True, return_sysid=False
            )
        state_hat = integrate_state(state_hat, wm_out["delta"].float(), slot_mask)
        obs_hist = torch.cat((obs_hist[:, 1:], state_hat.proprio_obs().unsqueeze(1)), dim=1)
        act_hist = torch.cat((act_hist[:, 1:], a_j.unsqueeze(1)), dim=1)

        k = j + 1
        if k in horizons:
            s_true = WAVState.unpack_vector(win["state_fut"][:, j, :])
            pred_v = torch.cat(
                (state_hat.q * slot_mask, state_hat.qd * slot_mask, state_hat.root_pos[:, 2:3],
                 state_hat.root_lin_vel, state_hat.root_ang_vel, state_hat.projected_gravity()),
                dim=-1,
            )
            true_v = torch.cat(
                (s_true.q * slot_mask, s_true.qd * slot_mask, s_true.root_pos[:, 2:3],
                 s_true.root_lin_vel, s_true.root_ang_vel, s_true.projected_gravity()),
                dim=-1,
            )
            mse_s = ((pred_v - true_v) ** 2).sum()
            var_s = ((true_v - true_v.mean(dim=0, keepdim=True)) ** 2).sum().clamp(min=1e-6)
            res[f"target_nse_{k}"] = float((mse_s / var_s).item())
            q_sq = (((state_hat.q - s_true.q) ** 2) * slot_mask).sum(dim=-1) / slot_mask.sum().clamp(min=1.0)
            res[f"target_q_rmse_{k}"] = float(torch.sqrt(q_sq.mean()).item())
            leg_mask = slot_mask[:12]
            leg_sq = (((state_hat.q[:, :12] - s_true.q[:, :12]) ** 2) * leg_mask).sum(dim=-1) / leg_mask.sum().clamp(min=1.0)
            res[f"target_leg_rmse_{k}"] = float(torch.sqrt(leg_sq.mean()).item())
    return res


def _imagination_policy_and_critic_update(
    wav: WAVTransformer,
    bridge: Optional[PartyMimicExternalBridge],
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    buf: TargetEpisodeBuffer,
    ref_env: BlackBoxTargetEnv,
    fk: DifferentiableFK,
    cfg: AdaptConfig,
) -> Dict[str, float]:
    """Stage 2: T=32 differentiable imagination BPTT policy update + TD(lambda=0.95) critic update."""
    device = cfg.device
    morph = ref_env.morph
    kappa_r = morph.kappa.to(device)
    slot_mask = morph.slot_mask.to(device)
    length_scale = morph.length_scale
    rew_cfg = RewardConfig(sigma_pos=cfg.sigma_pos, sigma_rot=cfg.sigma_rot)

    # Pre-cache clip end frame indices (pure reference metadata, zero simulator physics)
    clip_starts = []
    clip_ends = []
    acc_start = 0
    for ci in range(ref_env.num_clips):
        clen = ref_env.get_reference_clip_length(ci)
        clip_starts.append(acc_start)
        clip_ends.append(acc_start + clen - 1)
        acc_start += clen
    clip_end_t = torch.tensor(clip_ends, dtype=torch.long, device=device)
    use_value = cfg.mode != "no_value"

    ret_vals, bc_vals, val_losses = [], [], []

    for _ in range(cfg.policy_steps_per_round):
        starts = buf.sample_imag_starts(batch_size=cfg.imag_batch_size, hist_len=50, pm_hist_len=10)
        if starts is None:
            break
        B = starts["state_0"].shape[0]
        obs_hist = starts["obs_hist"]
        act_hist = starts["act_hist"]
        pm_hist = starts["pm_obs_hist"]
        state = WAVState.unpack_vector(starts["state_0"])
        a_prev = starts["a_prev_0"]
        f0 = starts["frame_idx"]
        c0 = starts["clip_id"]
        c_end = clip_end_t[c0]
        kappa_b = kappa_r.unsqueeze(0).expand(B, -1)

        # Freeze WAV context & WM during policy BPTT
        if cfg.policy_type == "external_pm":
            assert bridge is not None
            wav.set_role_trainable(context=False, world_model=False, action=False, value=False, aux_sysid=False)
            bridge.configure_trainable(train_decoder_only=True)
        else:
            wav.set_role_trainable(context=False, world_model=False, action=True, value=False, aux_sysid=False)

        opt_actor.zero_grad(set_to_none=True)
        rewards_l, dones_l, clip_end_l = [], [], []
        bc_l = []
        val_inputs_l, v_steps_l = [], []

        # Anchor reference horizontal xy at rollout start t=0 (fixed over t=0..31 so drift during
        # imagination is fully penalized, without pre-existing drift saturating d_0=1)
        if cfg.anchor_imag_start_xy and cfg.reference_forcing == "none":
            ref_t0 = ref_env.get_reference_frames(f0)
            xy_shift_0 = torch.zeros(B, 1, 3, device=device)
            xy_shift_0[:, 0, :2] = (state.root_pos[:, :2] - ref_t0["root_pos"][:, :2]).detach()
        else:
            xy_shift_0 = None

        for step_t in range(cfg.imag_horizon):
            ft = torch.minimum(f0 + step_t, c_end)
            ft1 = torch.minimum(f0 + step_t + 1, c_end)

            # Pure reference motion readout (zero simulator state!)
            ref_curr = ref_env.get_reference_frames(ft)
            ref_next = ref_env.get_reference_frames(ft1)

            # Build WAV reference window (for Value head & URA internal actor)
            offsets = sample_ref_offsets(B, device, deterministic=False)
            fut_idx = torch.minimum(ft.unsqueeze(-1) + offsets, c_end.unsqueeze(-1))
            ref_win_frames = ref_env.get_reference_frames(fut_idx.reshape(-1))
            ref_win_bp = ref_win_frames["body_pos_w"].view(B, 6, 14, 3)
            if xy_shift_0 is not None:
                ref_win_bp = ref_win_bp + xy_shift_0.unsqueeze(1)
            ref_w = build_ref_window(
                ref_win_bp,
                ref_win_frames["body_rot_w"].view(B, 6, 14, 3, 3),
                ref_win_frames["q_slot"].view(B, 6, NUM_SLOTS),
                offsets,
                state.root_pos,
                state.root_quat,
                length_scale,
                slot_mask,
                reference_forcing=cfg.reference_forcing,
            )

            h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)

            if cfg.policy_type == "external_pm":
                assert bridge is not None
                # Differentiably reconstruct 87-D PartyMimic obs from imagined state
                if step_t > 0:
                    o_pm_t = bridge.reconstruct_pm_obs(state, a_prev, ref_curr["root_R"])
                    pm_hist = torch.cat((pm_hist[:, 1:], o_pm_t.unsqueeze(1)), dim=1)
                # Pure reference 65-D PartyMimic goal
                # Direct index gather of native joint positions & velocities
                ref_q_nat = torch.index_select(ref_next["q_slot"], -1, bridge.native_to_slot)
                ref_qd_nat = torch.index_select(ref_next["qd_slot"], -1, bridge.native_to_slot)
                pm_goal = compute_pm_goal_from_ref(
                    ref_curr["root_pos"],
                    ref_curr["root_R"],
                    ref_next["root_pos"],
                    ref_next["root_R"],
                    ref_next["root_lin_vel_w"],
                    ref_next["root_ang_vel_w"],
                    ref_q_nat,
                    ref_qd_nat,
                )
                a_t, _ = bridge.forward_canonical(pm_hist, pm_goal, use_init_policy=False)
                if cfg.alpha_bc > 0.0:
                    bc_l.append(bridge.bc_anchor_loss(pm_hist, pm_goal, a_canon_live=a_t))
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    a_t = wav.forward_actor(kappa_b, h_rec, ref_w).float()

            a_step = a_t
            if cfg.imag_action_noise > 0.0:
                a_step = (a_t + torch.randn_like(a_t) * cfg.imag_action_noise) * slot_mask.unsqueeze(0)

            base_s = state.base_state_token(length_scale)
            if cfg.imag_height_noise > 0.0 or cfg.imag_vel_noise > 0.0:
                ns = torch.zeros_like(base_s)
                ns[:, 0] = torch.randn(B, device=device) * (cfg.imag_height_noise / length_scale)
                ns[:, 1:4] = torch.randn(B, 3, device=device) * (cfg.imag_vel_noise / length_scale)
                base_s_wm = base_s + ns
            else:
                base_s_wm = base_s

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                wm_ctx = wav.encode_wm_context(kappa_b, h_old, h_rec, base_s_wm)
                delta = wav.predict_delta_from_cache(wm_ctx, a_step, denormalize=True).float()
                h_old_p = wm_ctx["h_old_pooled"].float()
                m_sum = wm_ctx["morph_summary"].float()
                v_curr = (
                    wav.forward_value(h_old_p, state.proprio_obs(), base_s, ref_w, m_sum).float()
                    if use_value
                    else torch.zeros(B, device=device)
                )

            val_inputs_l.append(
                (h_old_p.detach(), state.proprio_obs().detach(), base_s.detach(), ref_w.detach(), m_sum.detach())
            )
            v_steps_l.append(v_curr.detach())

            next_state = integrate_state(state, delta, slot_mask)
            bp, bq, _, bv, bw = fk.forward_state_with_vel(next_state)
            r_t, d_t, _ = compute_tracking_reward_and_done(
                bp, bq, bv, bw,
                ref_next["body_pos_w"] + xy_shift_0 if xy_shift_0 is not None else ref_next["body_pos_w"],
                ref_next["body_quat_w"],
                ref_next["body_lin_vel_w"],
                ref_next["body_ang_vel_w"],
                next_state.q,
                morph.q_lo_slot,
                morph.q_hi_slot,
                a_t,
                a_prev,
                slot_mask,
                length_scale=length_scale,
                cfg=rew_cfg,
                reference_forcing=cfg.reference_forcing,
            )
            rewards_l.append(r_t)
            dones_l.append(d_t)
            clip_end_l.append((f0 + step_t + 1) >= c_end)

            state = next_state
            a_prev = a_t
            obs_hist = torch.cat((obs_hist[:, 1:], state.proprio_obs().unsqueeze(1)), dim=1)
            act_hist = torch.cat((act_hist[:, 1:], a_step.unsqueeze(1)), dim=1)

        # Terminal value bootstrap V(s_hat_T)
        if use_value:
            fT = torch.minimum(f0 + cfg.imag_horizon, c_end)
            offsets_T = sample_ref_offsets(B, device, deterministic=False)
            fut_T = torch.minimum(fT.unsqueeze(-1) + offsets_T, c_end.unsqueeze(-1))
            ref_T_frames = ref_env.get_reference_frames(fut_T.reshape(-1))
            ref_T_bp = ref_T_frames["body_pos_w"].view(B, 6, 14, 3)
            if xy_shift_0 is not None:
                ref_T_bp = ref_T_bp + xy_shift_0.unsqueeze(1)
            ref_w_T = build_ref_window(
                ref_T_bp,
                ref_T_frames["body_rot_w"].view(B, 6, 14, 3, 3),
                ref_T_frames["q_slot"].view(B, 6, NUM_SLOTS),
                offsets_T,
                state.root_pos,
                state.root_quat,
                length_scale,
                slot_mask,
                reference_forcing=cfg.reference_forcing,
            )
            h_old_T, h_rec_T, _, _ = build_history_tokens(obs_hist, act_hist)
            base_s_T = state.base_state_token(length_scale)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                wm_ctx_T = wav.encode_wm_context(kappa_b, h_old_T, h_rec_T, base_s_T)
                v_T = wav.forward_value(
                    wm_ctx_T["h_old_pooled"].float(),
                    state.proprio_obs(),
                    base_s_T,
                    ref_w_T,
                    wm_ctx_T["morph_summary"].float(),
                ).float()
        else:
            v_T = None

        rewards = torch.stack(rewards_l, dim=0)
        dones = torch.stack(dones_l, dim=0)
        clip_end_m = torch.stack(clip_end_l, dim=0)
        v_steps = torch.stack(v_steps_l, dim=0)
        v_next_steps = (
            torch.cat((v_steps[1:], v_T.detach().unsqueeze(0)), dim=0) if v_T is not None else None
        )

        J, _, _ = compute_imagined_return(
            rewards,
            dones,
            v_bootstrap=v_T,
            gamma=rew_cfg.gamma,
            clip_end_mask=clip_end_m,
            v_steps=v_next_steps,
        )
        bc_loss = torch.stack(bc_l).mean() if bc_l else torch.zeros((), device=device)
        if cfg.alpha_bc > 0.0:
            # TD3+BC scale normalization (Fujimoto & Gu 2021 / SPEC.md §6.2)
            j_scale = J.abs().mean().detach().clamp(min=1.0)
            loss_actor = -(J.mean() / j_scale) + cfg.alpha_bc * bc_loss
        else:
            loss_actor = -J.mean()
        loss_actor.backward()

        act_params = bridge.trainable_parameters() if cfg.policy_type == "external_pm" else list(wav.action_parameters())
        torch.nn.utils.clip_grad_norm_(act_params, cfg.grad_clip)
        opt_actor.step()

        ret_vals.append(float(J.mean().detach().item()))
        bc_vals.append(float(bc_loss.detach().item()))

        # Critic update via TD(lambda=0.95) on detached imagined rollout
        if use_value and v_T is not None:
            wav.set_role_trainable(context=False, world_model=False, action=False, value=True, aux_sysid=False)
            opt_critic.zero_grad(set_to_none=True)
            td_targets = compute_td_lambda_targets(
                rewards.detach(), dones.detach(), v_steps, v_T.detach(),
                gamma=rew_cfg.gamma, td_lambda=rew_cfg.td_lambda,
            )
            v_preds = torch.stack([wav.forward_value(*inp) for inp in val_inputs_l], dim=0)
            loss_v = F.mse_loss(v_preds, td_targets)
            loss_v.backward()
            torch.nn.utils.clip_grad_norm_(list(wav.value_parameters()), cfg.grad_clip)
            opt_critic.step()
            val_losses.append(float(loss_v.detach().item()))

    return {
        "imag_return": sum(ret_vals) / max(len(ret_vals), 1),
        "bc_loss": sum(bc_vals) / max(len(bc_vals), 1),
        "val_loss": sum(val_losses) / max(len(val_losses), 1),
        "policy_steps": len(ret_vals),
    }


@torch.no_grad()
def _collect_target_rollouts(
    env: BlackBoxTargetEnv,
    buf: TargetEpisodeBuffer,
    policy_type: str,
    bridge: Optional[PartyMimicExternalBridge],
    wav: WAVTransformer,
    step_budget: int,
    expl_noise: float = 0.0,
    use_bf16: bool = True,
) -> int:
    """Collect strictly <= step_budget privilege-free transitions from BlackBoxTargetEnv."""
    N = env.num_envs
    device = env.device
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)
    kappa_b = morph.kappa.to(device).unsqueeze(0).expand(N, -1)

    step_out = env.reset()
    pm_hist = step_out.pm_obs.unsqueeze(1).repeat(1, 10, 1)
    obs_h10 = step_out.obs_proprio.unsqueeze(1).repeat(1, 10, 1)
    act_h10 = torch.zeros(N, 10, NUM_SLOTS, device=device)
    a_prev = torch.zeros(N, NUM_SLOTS, device=device)

    # Per-env active episode accumulators
    ep_s: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_o: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_b: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_ap: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_a: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_pm: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_f: List[List[torch.Tensor]] = [[] for _ in range(N)]
    ep_c: List[List[torch.Tensor]] = [[] for _ in range(N)]

    def flush_env(ei: int) -> None:
        if len(ep_s[ei]) >= 2:
            buf.add_episode(
                torch.stack(ep_s[ei], dim=0),
                torch.stack(ep_o[ei], dim=0),
                torch.stack(ep_b[ei], dim=0),
                torch.stack(ep_ap[ei], dim=0),
                torch.stack(ep_a[ei], dim=0),
                torch.stack(ep_pm[ei], dim=0),
                torch.stack(ep_f[ei], dim=0),
                torch.stack(ep_c[ei], dim=0),
            )
        ep_s[ei].clear(); ep_o[ei].clear(); ep_b[ei].clear(); ep_ap[ei].clear()
        ep_a[ei].clear(); ep_pm[ei].clear(); ep_f[ei].clear(); ep_c[ei].clear()

    collected = 0
    while collected < step_budget:
        if policy_type == "external_pm":
            assert bridge is not None
            a_canon, _ = bridge.forward_canonical(pm_hist, step_out.pm_goal, use_init_policy=False)
        else:
            offsets = sample_ref_offsets(N, device, deterministic=True)
            clip_ends_all = []
            acc = 0
            for ci in range(env.num_clips):
                acc += env.get_reference_clip_length(ci)
                clip_ends_all.append(acc - 1)
            c_end_t = torch.tensor(clip_ends_all, dtype=torch.long, device=device)[step_out.clip_id]
            fut = torch.minimum(step_out.frame_idx.unsqueeze(-1) + offsets, c_end_t.unsqueeze(-1))
            ref_f = env.get_reference_frames(fut.reshape(-1))
            ref_w = build_ref_window(
                ref_f["body_pos_w"].view(N, 6, 14, 3),
                ref_f["body_rot_w"].view(N, 6, 14, 3, 3),
                ref_f["q_slot"].view(N, 6, NUM_SLOTS),
                offsets,
                step_out.wav_state_est.root_pos,
                step_out.wav_state_est.root_quat,
                morph.length_scale,
                slot_mask,
            )
            h_rec = torch.cat((obs_h10, act_h10), dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                a_canon = wav.forward_actor(kappa_b, h_rec, ref_w).float()

        if expl_noise > 0.0:
            a_canon = (a_canon + torch.randn_like(a_canon) * expl_noise) * slot_mask.unsqueeze(0)

        # Record privilege-free state/obs BEFORE stepping
        sv_all = step_out.wav_state_est.pack_vector()
        can_take = min(N, step_budget - collected)
        for ei in range(can_take):
            ep_s[ei].append(sv_all[ei].clone())
            ep_o[ei].append(step_out.obs_proprio[ei].clone())
            ep_b[ei].append(step_out.base_state_est[ei].clone())
            ep_ap[ei].append(a_prev[ei].clone())
            ep_a[ei].append(a_canon[ei].clone())
            ep_pm[ei].append(step_out.pm_obs[ei].clone())
            ep_f[ei].append(step_out.frame_idx[ei].clone())
            ep_c[ei].append(step_out.clip_id[ei].clone())
        collected += can_take

        next_out = env.step(a_canon, action_space="canonical")
        a_prev = a_canon.clone()

        done_ids = next_out.done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            # Append final state to terminated episodes before flushing
            sv_next = next_out.wav_state_est.pack_vector()
            for ei in done_ids.tolist():
                if ei < can_take:
                    ep_s[ei].append(sv_next[ei].clone())
                    ep_o[ei].append(next_out.obs_proprio[ei].clone())
                    ep_b[ei].append(next_out.base_state_est[ei].clone())
                    ep_ap[ei].append(a_prev[ei].clone())
                    ep_a[ei].append(torch.zeros_like(a_canon[ei]))
                    ep_pm[ei].append(next_out.pm_obs[ei].clone())
                    ep_f[ei].append(next_out.frame_idx[ei].clone())
                    ep_c[ei].append(next_out.clip_id[ei].clone())
                flush_env(ei)
            # Reset done envs to random clips (and random start offsets for diversity)
            rand_clips = torch.randint(0, env.num_clips, (done_ids.numel(),), device=device)
            step_out_r = env.reset(clip_indices=rand_clips, env_ids=done_ids)
            step_out = step_out_r
            pm_hist = torch.cat((pm_hist[:, 1:], step_out.pm_obs.unsqueeze(1)), dim=1)
            obs_h10 = torch.cat((obs_h10[:, 1:], step_out.obs_proprio.unsqueeze(1)), dim=1)
            act_h10 = torch.cat((act_h10[:, 1:], a_prev.unsqueeze(1)), dim=1)
            pm_hist[done_ids] = step_out.pm_obs[done_ids].unsqueeze(1).expand(-1, 10, -1)
            obs_h10[done_ids] = step_out.obs_proprio[done_ids].unsqueeze(1).expand(-1, 10, -1)
            act_h10[done_ids] = 0.0
            a_prev[done_ids] = 0.0
        else:
            step_out = next_out
            pm_hist = torch.cat((pm_hist[:, 1:], step_out.pm_obs.unsqueeze(1)), dim=1)
            obs_h10 = torch.cat((obs_h10[:, 1:], step_out.obs_proprio.unsqueeze(1)), dim=1)
            act_h10 = torch.cat((act_h10[:, 1:], a_prev.unsqueeze(1)), dim=1)

    for ei in range(N):
        flush_env(ei)

    assert collected <= step_budget, f"Exceeded budget: {collected} > {step_budget}"
    return collected


@torch.no_grad()
def evaluate_policy_on_suite(
    clips: Sequence[ClipSpec],
    suite_label: str,
    profile: str,
    policy_type: str,
    bridge: Optional[PartyMimicExternalBridge],
    wav: Optional[WAVTransformer],
    device: str = "cuda:0",
    estimator_mode: str = "clean",
    use_bf16: bool = True,
) -> SuiteMetrics:
    """Evaluate a frozen policy deterministically on all clips in a suite using SPEC.md §7.3 metrics."""
    num_clips = len(clips)
    env = BlackBoxTargetEnv(
        clips=clips,
        profile=profile,
        num_envs=num_clips,
        device=device,
        estimator_mode=estimator_mode,
        seed=0,
    )
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)
    kappa_b = morph.kappa.to(device).unsqueeze(0).expand(num_clips, -1)

    clip_raw_lens = [env.get_reference_clip_length(ci) for ci in range(num_clips)]
    clip_lens = [max(1, clen - 1) for clen in clip_raw_lens]  # aligned with baselines.py (clip_len - 1 transitions)
    clip_end_frames = []
    acc_end = 0
    for clen in clip_raw_lens:
        acc_end += clen
        clip_end_frames.append(acc_end - 1)
    clip_end_t = torch.tensor(clip_end_frames, dtype=torch.long, device=device)
    max_len = max(clip_lens)

    step_out = env.reset(clip_indices=torch.arange(num_clips, device=device))
    pm_hist = step_out.pm_obs.unsqueeze(1).repeat(1, 10, 1)
    obs_h10 = step_out.obs_proprio.unsqueeze(1).repeat(1, 10, 1)
    act_h10 = torch.zeros(num_clips, 10, NUM_SLOTS, device=device)

    r_bp_buf = torch.zeros(max_len, num_clips, 14, 3, device=device)
    ref_bp_buf = torch.zeros(max_len, num_clips, 14, 3, device=device)
    r_quat_buf = torch.zeros(max_len, num_clips, 4, device=device)
    ref_quat_buf = torch.zeros(max_len, num_clips, 4, device=device)
    r_q_buf = torch.zeros(max_len, num_clips, NUM_SLOTS, device=device)
    ref_q_buf = torch.zeros(max_len, num_clips, NUM_SLOTS, device=device)
    alive_buf = torch.zeros(max_len, num_clips, dtype=torch.bool, device=device)
    fell_flag = torch.zeros(num_clips, dtype=torch.bool, device=device)
    still_alive = torch.ones(num_clips, dtype=torch.bool, device=device)

    for t in range(max_len):
        r_bp, ref_bp, r_quat, ref_quat, r_q, ref_q = env.eval_mocap_pose()
        r_bp_buf[t] = r_bp
        ref_bp_buf[t] = ref_bp
        r_quat_buf[t] = r_quat
        ref_quat_buf[t] = ref_quat
        r_q_buf[t] = r_q
        ref_q_buf[t] = ref_q
        for ci in range(num_clips):
            if t < clip_lens[ci] and still_alive[ci]:
                alive_buf[t, ci] = True

        if policy_type == "external_pm":
            assert bridge is not None
            a_canon, _ = bridge.forward_canonical(pm_hist, step_out.pm_goal, use_init_policy=False)
        else:
            assert wav is not None
            offsets = sample_ref_offsets(num_clips, device, deterministic=True)
            c_end_eval = clip_end_t[step_out.clip_id]
            fut = torch.minimum(step_out.frame_idx.unsqueeze(-1) + offsets, c_end_eval.unsqueeze(-1))
            ref_f = env.get_reference_frames(fut.reshape(-1))
            ref_w = build_ref_window(
                ref_f["body_pos_w"].view(num_clips, 6, 14, 3),
                ref_f["body_rot_w"].view(num_clips, 6, 14, 3, 3),
                ref_f["q_slot"].view(num_clips, 6, NUM_SLOTS),
                offsets,
                step_out.wav_state_est.root_pos,
                step_out.wav_state_est.root_quat,
                morph.length_scale,
                slot_mask,
            )
            h_rec = torch.cat((obs_h10, act_h10), dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                a_canon = wav.forward_actor(kappa_b, h_rec, ref_w).float()

        step_out = env.step(a_canon, action_space="canonical")
        pm_hist = torch.cat((pm_hist[:, 1:], step_out.pm_obs.unsqueeze(1)), dim=1)
        obs_h10 = torch.cat((obs_h10[:, 1:], step_out.obs_proprio.unsqueeze(1)), dim=1)
        act_h10 = torch.cat((act_h10[:, 1:], a_canon.unsqueeze(1)), dim=1)

        fell_flag |= step_out.fell & still_alive
        for ci in range(num_clips):
            if t + 1 >= clip_lens[ci] or step_out.fell[ci]:
                still_alive[ci] = False
        if not still_alive.any():
            break

    episodes: List[EpisodeMetrics] = []
    for ci, sp in enumerate(clips):
        T_c = clip_lens[ci]
        ep = compute_episode_metrics(
            clip_id=sp.clip_id,
            suite=suite_label,
            robot_body_pos=r_bp_buf[:T_c, ci],
            ref_body_pos=ref_bp_buf[:T_c, ci],
            robot_root_quat=r_quat_buf[:T_c, ci],
            ref_root_quat=ref_quat_buf[:T_c, ci],
            robot_q=r_q_buf[:T_c, ci],
            ref_q=ref_q_buf[:T_c, ci],
            alive_mask=alive_buf[:T_c, ci],
            fell=bool(fell_flag[ci].item()),
            length_scale=morph.length_scale,
            slot_mask=slot_mask,
        )
        episodes.append(ep)

    del env
    torch.cuda.empty_cache()
    return aggregate_suite_metrics(suite_label, episodes)


def run_ura_adaptation(cfg: AdaptConfig) -> Dict[str, object]:
    """Run full minute-scale URA closed-loop adaptation + before/after evaluation."""
    t_wall0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.save_dir, exist_ok=True)
    device = cfg.device

    # 1. Resolve target adaptation clips
    if cfg.specialist_clip_id is not None:
        all_specs = get_suite_clips("all_20")
        matched = [sp for sp in all_specs if sp.clip_id == cfg.specialist_clip_id]
        if not matched:
            raise ValueError(f"Unknown specialist_clip_id={cfg.specialist_clip_id!r}")
        adapt_clips = matched
    else:
        adapt_clips = get_suite_clips(cfg.adapt_clips_suite)

    # 2. Initialize WAV model (pretrained or scratch depending on cfg.mode)
    wav_cfg = WAVConfig()
    if cfg.mode == "scratch_wm":
        wav = WAVTransformer(wav_cfg).to(device)
    else:
        if cfg.wav_ckpt is None or not os.path.exists(cfg.wav_ckpt):
            raise FileNotFoundError(
                f"Mode {cfg.mode!r} requires a valid pretrained --wav_ckpt, got {cfg.wav_ckpt!r}"
            )
        ck = torch.load(cfg.wav_ckpt, map_location=device, weights_only=False)
        if "wav_cfg" in ck:
            wav_cfg = WAVConfig(**ck["wav_cfg"])
        wav = WAVTransformer(wav_cfg).to(device)
        wav.load_state_dict(ck["state_dict"])

    # 3. Initialize target policy (external PartyMimic 250k tracker OR URA internal actor)
    target_env = BlackBoxTargetEnv(
        clips=adapt_clips,
        profile=cfg.suite,
        num_envs=cfg.collect_num_envs,
        device=device,
        estimator_mode=cfg.estimator_mode,
        seed=cfg.seed,
    )
    morph = target_env.morph
    fk = DifferentiableFK(morph, device=device)

    bridge: Optional[PartyMimicExternalBridge] = None
    if cfg.policy_type == "external_pm":
        bridge = PartyMimicExternalBridge(ckpt_path=cfg.pm_ckpt, morph=morph, device=device)
        bridge.configure_trainable(train_decoder_only=True)
        actor_params = bridge.trainable_parameters()
    else:
        actor_params = list(wav.action_parameters())

    # 4. Evaluate BEFORE adaptation (Round 0)
    eval_suite_clips: Dict[str, List[ClipSpec]] = {}
    if cfg.specialist_clip_id is not None:
        eval_suite_clips[cfg.specialist_clip_id] = adapt_clips
    for sname in cfg.eval_suites:
        if sname not in eval_suite_clips:
            eval_suite_clips[sname] = get_suite_clips(sname)

    before_metrics: Dict[str, dict] = {}
    for sname, sclips in eval_suite_clips.items():
        sm = evaluate_policy_on_suite(
            sclips, sname, cfg.suite, cfg.policy_type, bridge, wav,
            device=device, estimator_mode=cfg.estimator_mode, use_bf16=cfg.use_bf16,
        )
        before_metrics[sname] = sm.summary_dict()
        print(
            f"[BEFORE] {sname} ({cfg.suite}): succ={sm.success_rate_pct:.1f}% fall={sm.fall_rate_pct:.1f}% "
            f"comp={sm.completion_pct:.1f}% MPJPE={sm.mpjpe_cm:.2f}cm G-MPJPE={sm.g_mpjpe_cm:.2f}cm "
            f"JMAE={sm.joint_mae_rad:.4f}rad",
            flush=True,
        )

    # 5. Configure role trainability & optimizers for Stage 1 & Stage 2
    train_ctx = cfg.adapt_context or (cfg.mode == "scratch_wm")
    wm_params = (
        list(wav.context_parameters()) + list(wav.world_model_parameters())
        if train_ctx
        else list(wav.world_model_parameters())
    )
    opt_wm = torch.optim.AdamW(wm_params, lr=cfg.lr_wm, weight_decay=cfg.weight_decay)
    opt_actor = torch.optim.AdamW(actor_params, lr=cfg.lr_actor, weight_decay=cfg.weight_decay)
    opt_critic = torch.optim.AdamW(list(wav.value_parameters()), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)

    # 6. Multi-round closed-loop adaptation strictly within max_target_steps
    buf = TargetEpisodeBuffer(device=device)
    total_budget = cfg.max_target_steps
    base_per_round = total_budget // cfg.num_rounds
    rem = total_budget % cfg.num_rounds
    round_logs = []
    total_steps_used = 0

    for rnd in range(1, cfg.num_rounds + 1):
        t_r0 = time.perf_counter()
        steps_this_round = base_per_round + (1 if rnd <= rem else 0)
        collected = _collect_target_rollouts(
            target_env,
            buf,
            cfg.policy_type,
            bridge,
            wav,
            step_budget=steps_this_round,
            expl_noise=cfg.collect_expl_noise,
            use_bf16=cfg.use_bf16,
        )
        total_steps_used += collected
        assert total_steps_used <= total_budget

        # If scratch_wm, initialize empirical delta stats on Round 1 directly from target buffer
        if cfg.mode == "scratch_wm" and rnd == 1:
            d_mean, d_std = buf.compute_delta_stats(morph.slot_mask)
            wav.delta_mean.copy_(d_mean)
            wav.delta_std.copy_(d_std)

        wm_nse_before = _eval_target_wm_nse(
            wav, buf, morph.kappa, morph.slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=min(64, max(16, cfg.wm_batch_size)), use_bf16=cfg.use_bf16,
        )

        # ---- Stage 1: World-Model Calibration ----
        if cfg.mode == "frozen_wm":
            wm_steps = 0
        elif cfg.mode == "scratch_wm":
            wm_steps = cfg.scratch_wm_steps_per_round
        else:
            wm_steps = cfg.wm_steps_per_round

        wav.set_role_trainable(
            context=train_ctx and (wm_steps > 0),
            world_model=(wm_steps > 0),
            action=False,
            value=False,
            aux_sysid=False,  # STRICTLY NEVER trained/used during adaptation
        )
        wm_log = _calibrate_wm_on_target(
            wav,
            opt_wm,
            buf,
            morph.kappa,
            morph.slot_mask,
            morph.length_scale,
            num_steps=wm_steps,
            batch_size=cfg.wm_batch_size,
            k_steps=cfg.wm_horizon,
            grad_clip=cfg.grad_clip,
            use_bf16=cfg.use_bf16,
        )
        wm_nse_after = _eval_target_wm_nse(
            wav, buf, morph.kappa, morph.slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=min(64, max(16, cfg.wm_batch_size)), use_bf16=cfg.use_bf16,
        )

        # ---- Stage 2: Differentiable Imagination Policy & Critic Update ----
        pol_log = _imagination_policy_and_critic_update(
            wav, bridge, opt_actor, opt_critic, buf, target_env, fk, cfg
        )

        r_time = time.perf_counter() - t_r0
        r_rec = {
            "round": rnd,
            "steps_collected": collected,
            "total_steps_used": total_steps_used,
            "round_wall_s": round(r_time, 2),
            "wm_before": {k: round(v, 5) for k, v in wm_nse_before.items()},
            "wm_after": {k: round(v, 5) for k, v in wm_nse_after.items()},
            "wm_train": {k: round(v, 5) if isinstance(v, float) else v for k, v in wm_log.items()},
            "policy_train": {k: round(v, 5) if isinstance(v, float) else v for k, v in pol_log.items()},
        }
        round_logs.append(r_rec)
        print(
            f"[Round {rnd}/{cfg.num_rounds}] steps={total_steps_used}/{total_budget} ({r_time:.1f}s) | "
            f"WM NSE32: {wm_nse_before.get('target_nse_32', float('nan')):.4f} -> "
            f"{wm_nse_after.get('target_nse_32', float('nan')):.4f} | "
            f"imag_J={pol_log['imag_return']:.3f} bc={pol_log['bc_loss']:.5f}",
            flush=True,
        )

    del target_env
    torch.cuda.empty_cache()

    # 7. Evaluate AFTER adaptation
    after_metrics: Dict[str, dict] = {}
    after_per_clip: Dict[str, list] = {}
    for sname, sclips in eval_suite_clips.items():
        sm = evaluate_policy_on_suite(
            sclips, sname, cfg.suite, cfg.policy_type, bridge, wav,
            device=device, estimator_mode=cfg.estimator_mode, use_bf16=cfg.use_bf16,
        )
        after_metrics[sname] = sm.summary_dict()
        after_per_clip[sname] = [ep.to_dict() for ep in sm.per_clip]
        b_m = before_metrics[sname]
        print(
            f"[AFTER ] {sname} ({cfg.suite}): succ={b_m['success_rate_pct']:.1f}%->{sm.success_rate_pct:.1f}% "
            f"fall={b_m['fall_rate_pct']:.1f}%->{sm.fall_rate_pct:.1f}% "
            f"comp={b_m['completion_pct']:.1f}%->{sm.completion_pct:.1f}% "
            f"MPJPE={b_m['mpjpe_cm']:.2f}->{sm.mpjpe_cm:.2f}cm "
            f"G-MPJPE={b_m['g_mpjpe_cm']:.2f}->{sm.g_mpjpe_cm:.2f}cm "
            f"JMAE={b_m['joint_mae_rad']:.4f}->{sm.joint_mae_rad:.4f}rad",
            flush=True,
        )

    # 8. Save adapted policy weights & complete JSON report
    report = {
        "config": asdict(cfg),
        "total_target_steps_used": total_steps_used,
        "max_target_steps_budget": total_budget,
        "total_wall_s": round(time.perf_counter() - t_wall0, 2),
        "before": before_metrics,
        "after": after_metrics,
        "after_per_clip": after_per_clip,
        "rounds": round_logs,
    }
    report_path = os.path.join(cfg.save_dir, "adapt_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    ckpt_out = os.path.join(cfg.save_dir, "adapted_policy.pt")
    save_payload = {
        "config": asdict(cfg),
        "wav_state_dict": wav.state_dict(),
    }
    if bridge is not None:
        save_payload["pm_pi_state_dict"] = bridge.pi.state_dict()
    torch.save(save_payload, ckpt_out)
    print(f"Saved report -> {report_path} and weights -> {ckpt_out}", flush=True)
    return report
