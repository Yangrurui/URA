"""Single-GPU & 6-GPU DDP pretraining loop for URA's 14.5M World-Action-Value (WAV) Transformer.

Implements SPEC.md Section 3.4:
- Cross-embodiment (Adam V2 multi-spec clusters + Unitree G1 29-DoF) or single-embodiment (Adam V2)
- Per-GPU gradient clipping (norm=1.0) and equal per-robot gradient averaging across ranks
- Stage A: k=8 open-loop world-model state prediction loss + beta=0.1 auxiliary SysID loss (Eq. 2)
- Stage B: T=32 differentiable imagination BPTT (Eq. 3, gamma=0.99) + TD(lambda=0.95) Value head
- Base LRs: WM=2e-4, Action=1e-4, Critic=2e-4 scaled by sqrt(world_size), cosine decay to 3% over first 78%
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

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
)
from ura.model import (
    DEFAULT_ADAM_V2_CKPT,
    PartyMimicExternalBridge,
    RewardConfig,
    WAVConfig,
    WAVTransformer,
    compute_imagined_return,
    compute_td_lambda_targets,
    compute_tracking_reward_and_done,
)
from ura.train.pretrain_envs import AdamV2PretrainEnv, UnitreeG1PretrainEnv, ZooRobotPretrainEnv


@dataclass
class PretrainConfig:
    mode: str = "cross"                 # "cross" (2-body) | "single" (1-body) | "cross66" (66-body zoo)
    num_envs_zoo: int = 256
    zoo_max_clips: int = 16
    robot_single: str = "adam_v2"       # used when world_size==1 and mode=="single"
    num_envs_adam: int = 512
    num_envs_g1: int = 256
    adam_max_clips: int = 600
    total_updates: int = 3000
    warmup_collect_steps: int = 110
    imag_start_upd: int = 100
    k_warmup_1: int = 100
    k_warmup_4: int = 250
    collect_steps_per_update: int = 4
    buffer_len: int = 192
    wm_batch_size: int = 256
    imag_batch_size: int = 128
    wm_horizon: int = 8                 # k = 8 open-loop (Eq. 2)
    imag_horizon: int = 32              # T = 32 BPTT (Eq. 3)
    wm_steps_per_iter: int = 2
    imag_steps_per_iter: int = 1
    imag_every: int = 1
    beta_sysid: float = 0.1
    lr_wm_base: float = 2e-4
    lr_act_base: float = 1e-4
    lr_val_base: float = 2e-4
    lr_scale_override: float = 0.0      # 0 => sqrt(world_size)
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    imag_action_noise: float = 0.1
    imag_height_noise: float = 0.01
    imag_vel_noise: float = 0.05
    behavior_noise_max: float = 0.12
    wav_actor_env_frac: float = 0.25    # fraction of envs driven by WAV actor during collection
    resample_spec_every: int = 150      # resample nominal spec cluster periodically
    log_every: int = 50
    eval_every: int = 200
    save_every: int = 500
    use_bf16: bool = True
    seed: int = 42
    save_dir: str = "/root/autodl-tmp/URA-repro-data/checkpoints/wav_cross"
    resume_ckpt: Optional[str] = None
    resume_lr_peak: float = 0.6
    resume_warmup_steps: int = 50
    milestone_every: int = 0
    rotate_after_eval: bool = False


class GPURingBuffer:
    """Contiguous GPU trajectory ring buffer for vectorized (50 + H) window sampling."""

    def __init__(self, capacity: int, num_envs: int, xi_dim: int, device: str):
        self.cap = int(capacity)
        self.num_envs = int(num_envs)
        self.device = device
        self.state_vec = torch.zeros((capacity, num_envs, STATE_VEC_DIM), device=device)
        self.obs = torch.zeros((capacity, num_envs, OBS_DIM), device=device)
        self.base_state = torch.zeros((capacity, num_envs, BASE_STATE_DIM), device=device)
        self.action = torch.zeros((capacity, num_envs, NUM_SLOTS), device=device)
        self.a_prev = torch.zeros((capacity, num_envs, NUM_SLOTS), device=device)
        self.xi = torch.zeros((capacity, num_envs, xi_dim), device=device)
        self.frame_idx = torch.zeros((capacity, num_envs), dtype=torch.long, device=device)
        self.ep_age = torch.zeros((capacity, num_envs), dtype=torch.long, device=device)
        self.ptr = 0
        self.size = 0
        self._cur_age = torch.zeros((num_envs,), dtype=torch.long, device=device)

    def clear(self) -> None:
        """Reset ring buffer completely (used when nominal morphology spec kappa_r changes)."""
        self.ptr = 0
        self.size = 0
        self.ep_age.zero_()
        self._cur_age.zero_()

    @torch.no_grad()
    def add_step(
        self,
        state: WAVState,
        obs: torch.Tensor,
        base_state: torch.Tensor,
        a_prev: torch.Tensor,
        action: torch.Tensor,
        xi: torch.Tensor,
        frame_idx: torch.Tensor,
        done_after: torch.Tensor,
    ) -> None:
        t = self.ptr
        self.state_vec[t].copy_(state.pack_vector())
        self.obs[t].copy_(obs)
        self.base_state[t].copy_(base_state)
        self.a_prev[t].copy_(a_prev)
        self.action[t].copy_(action)
        self.xi[t].copy_(xi)
        self.frame_idx[t].copy_(frame_idx)
        self._cur_age += 1
        self.ep_age[t].copy_(self._cur_age)
        # Reset age for environments whose episode terminated after this transition
        self._cur_age = torch.where(done_after, torch.zeros_like(self._cur_age), self._cur_age)

        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    @torch.no_grad()
    def sample_windows(
        self,
        batch_size: int,
        hist_len: int = 50,
        horizon: int = 8,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Sample (batch_size,) contiguous windows covering [t - hist_len + 1 .. t + horizon].

        Guarantees zero episode resets in the future [t .. t + horizon] and left-pads history
        steps prior to the episode start when an episode is shorter than hist_len (prevents DDP starvation).
        """
        need = hist_len + horizon
        min_ep = horizon + 1
        if self.size < min_ep + 1:
            return None

        if self.size < self.cap:
            chron_to_phys = torch.arange(self.size, device=self.device)
        else:
            chron_to_phys = (self.ptr + torch.arange(self.cap, device=self.device)) % self.cap

        # Prefer full unpadded windows (ep_age >= need); fall back to >= horizon + 1 with left-padding
        c_end_min_full = min(need - 1, self.size - 1)
        valid_coords = torch.empty((0, 2), dtype=torch.long, device=self.device)
        c_end_min = min_ep - 1
        if self.size >= need + 2:
            phys_full = chron_to_phys[c_end_min_full : self.size]
            vc_full = (self.ep_age[phys_full] >= need).nonzero(as_tuple=False)
            if vc_full.shape[0] >= 64:
                valid_coords = vc_full
                c_end_min = c_end_min_full
        if valid_coords.shape[0] < 64:
            c_end_min = min_ep - 1
            phys_all = chron_to_phys[c_end_min : self.size]
            valid_coords = (self.ep_age[phys_all] >= min_ep).nonzero(as_tuple=False)
            if valid_coords.shape[0] < 1:
                return None

        pick = torch.randint(0, valid_coords.shape[0], (batch_size,), device=self.device)
        c_end = valid_coords[pick, 0] + c_end_min  # (B,) chronological index of t + horizon
        env_idx = valid_coords[pick, 1]            # (B,)

        # Chronological start of this episode (clamped >= 0 within buffer)
        end_age = self.ep_age[chron_to_phys[c_end], env_idx]  # (B,)
        c_ep_start = (c_end - (end_age - 1)).clamp(min=0)     # (B,)

        rel = torch.arange(need, device=self.device).unsqueeze(0)  # (1, need)
        c_raw = (c_end - (need - 1)).unsqueeze(1) + rel          # (B, need)
        c_win = torch.maximum(c_raw, c_ep_start.unsqueeze(1))    # left-pad before episode start
        phys_win = chron_to_phys[c_win]                          # (B, need)
        env_exp = env_idx.unsqueeze(1).expand(-1, need)

        s_win = self.state_vec[phys_win, env_exp]      # (B, need, 75)
        o_win = self.obs[phys_win, env_exp]            # (B, need, 68)
        b_win = self.base_state[phys_win, env_exp]     # (B, need, 4)
        ap_win = self.a_prev[phys_win, env_exp]        # (B, need, 31)
        a_win = self.action[phys_win, env_exp]         # (B, need, 31)
        f_win = self.frame_idx[phys_win, env_exp]      # (B, need)
        # Anchor time t is at index hist_len - 1
        t0 = hist_len - 1
        xi_t = self.xi[phys_win[:, t0], env_idx]       # (B, xi_dim)

        return {
            "state_vec": s_win,
            "obs": o_win,
            "base_state": b_win,
            "a_prev": ap_win,
            "action": a_win,
            "frame_idx": f_win,
            "xi": xi_t,
        }


def _cosine_lr_mult(step: int, total_steps: int, decay_frac: float = 0.78, min_mult: float = 0.03) -> float:
    decay_steps = max(1, int(total_steps * decay_frac))
    if step >= decay_steps:
        return min_mult
    prog = float(step) / float(decay_steps)
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog))


def _resume_lr_mult(
    step_since_resume: int,
    rem_steps: int,
    peak_mult: float = 0.6,
    warmup_steps: int = 50,
    decay_frac: float = 0.78,
    min_mult: float = 0.03,
) -> float:
    if warmup_steps > 0 and step_since_resume < warmup_steps:
        frac = float(step_since_resume + 1) / float(warmup_steps)
        return min_mult + (peak_mult - min_mult) * frac
    s_eff = max(0, step_since_resume - warmup_steps)
    decay_steps = max(1, int(max(1, rem_steps - warmup_steps) * decay_frac))
    if s_eff >= decay_steps:
        return min_mult
    prog = float(s_eff) / float(decay_steps)
    return min_mult + 0.5 * (peak_mult - min_mult) * (1.0 + math.cos(math.pi * prog))


def _sync_clipped_grads(params, max_norm: float, world_size: int) -> float:
    """Per-GPU gradient norm clipping (1.0) followed by coalesced equal-weight AllReduce across ranks.

    Returns NaN and zeros grads across all ranks if any rank produces non-finite gradients.
    """
    param_list = [p for p in params if p.requires_grad and p.grad is not None]
    if not param_list:
        return 0.0
    grad_norm = float(torch.nn.utils.clip_grad_norm_(param_list, max_norm).item())
    is_fin = 1 if math.isfinite(grad_norm) else 0
    if world_size > 1:
        fin_t = torch.tensor([is_fin], device=param_list[0].device, dtype=torch.int32)
        dist.all_reduce(fin_t, op=dist.ReduceOp.MIN)
        is_fin = int(fin_t.item())
    if is_fin == 0:
        for p in param_list:
            p.grad.zero_()
        return float("nan")
    if world_size > 1:
        grads = [p.grad for p in param_list]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(float(world_size))
        for g, synced in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(synced)
    return grad_norm


def _compute_wm_open_loop_loss(
    wav: WAVTransformer,
    win: Dict[str, torch.Tensor],
    kappa_r: torch.Tensor,
    slot_mask: torch.Tensor,
    length_scale: float,
    k_steps: int,
    beta_sysid: float = 0.1,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute k-step open-loop world-model prediction loss + optional auxiliary SysID loss (Eq. 2)."""
    B = win["state_vec"].shape[0]
    t0 = 49  # index of step t in [0..49+k]
    device = kappa_r.device

    obs_hist = win["obs"][:, :50, :]       # (B, 50, 68)
    act_hist = win["a_prev"][:, :50, :]    # (B, 50, 31)
    state_hat = WAVState.unpack_vector(win["state_vec"][:, t0, :])
    kappa_b = kappa_r.unsqueeze(0).expand(B, -1)

    # Size-normalized per-component error scales matching 74-D delta layout
    # [dq(31), dqd(31), dv_h(3), dw_b(3), dz(1), dxy_h(2), drotvec_b(3)]
    delta_scale = wav.delta_std.clamp(min=1e-2).detach()  # (74,)
    active_mask_74 = torch.ones(DELTA_DIM, device=device)
    active_mask_74[:NUM_SLOTS] = slot_mask
    active_mask_74[NUM_SLOTS : 2 * NUM_SLOTS] = slot_mask
    denom_74 = active_mask_74.sum().clamp(min=1.0)

    total_state_loss = torch.zeros((), device=device)
    sysid_loss = torch.zeros((), device=device)
    step1_err_val = 0.0

    for j in range(k_steps):
        a_j = win["action"][:, t0 + j, :]
        s_true_next = WAVState.unpack_vector(win["state_vec"][:, t0 + j + 1, :])

        h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)
        base_s = state_hat.base_state_token(length_scale)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            wm_out = wav.forward_wm_step(
                kappa_b,
                h_old,
                h_rec,
                base_s,
                a_j,
                denormalize=True,
                return_sysid=(j == 0 and beta_sysid > 0.0),
            )
        delta_pred = wm_out["delta"].float()
        state_next_hat = integrate_state(state_hat, delta_pred, slot_mask)

        # Frame-local multi-step state error e(s_hat_{t+j+1}, s_{t+j+1}) in 74-D space
        err_74 = compute_state_delta(s_true_next, state_next_hat, slot_mask)
        # Normalize position/velocity errors by robot length scale r
        err_scaled = err_74.clone()
        err_scaled[:, 62:65] = err_scaled[:, 62:65] / length_scale  # dv_h
        err_scaled[:, 68:71] = err_scaled[:, 68:71] / length_scale  # dz, dxy_h
        norm_err = err_scaled / delta_scale.unsqueeze(0)
        step_loss = ((norm_err * norm_err) * active_mask_74.unsqueeze(0)).sum(dim=-1).mean() / denom_74
        total_state_loss = total_state_loss + step_loss
        if j == 0:
            step1_err_val = float(step_loss.detach().item())
            if beta_sysid > 0.0 and "xi_hat" in wm_out:
                sysid_loss = F.mse_loss(wm_out["xi_hat"].float(), win["xi"])

        # Feed predicted next state back open-loop into 50-step history
        state_hat = state_next_hat
        obs_hist = torch.cat((obs_hist[:, 1:], state_hat.proprio_obs().unsqueeze(1)), dim=1)
        act_hist = torch.cat((act_hist[:, 1:], a_j.unsqueeze(1)), dim=1)

    wm_state_loss = total_state_loss / float(k_steps)
    loss = wm_state_loss + beta_sysid * sysid_loss
    metrics = {
        "wm_loss": float(wm_state_loss.detach().item()),
        "wm_step1": step1_err_val,
        "sysid_loss": float(sysid_loss.detach().item()),
    }
    return loss, metrics


@torch.no_grad()
def evaluate_open_loop_nse(
    wav: WAVTransformer,
    buf: GPURingBuffer,
    kappa_r: torch.Tensor,
    slot_mask: torch.Tensor,
    length_scale: float,
    horizons: Tuple[int, ...] = (1, 8, 32),
    batch_size: int = 128,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Evaluate open-loop k-step Normalized Squared Error (NSE) & joint RMSE on buffer windows."""
    max_h = max(horizons)
    win = buf.sample_windows(batch_size=batch_size, hist_len=50, horizon=max_h)
    if win is None:
        return {f"nse_{h}": float("nan") for h in horizons}

    B = win["state_vec"].shape[0]
    t0 = 49
    obs_hist = win["obs"][:, :50, :]
    act_hist = win["a_prev"][:, :50, :]
    state_hat = WAVState.unpack_vector(win["state_vec"][:, t0, :])
    kappa_b = kappa_r.unsqueeze(0).expand(B, -1)

    out: Dict[str, float] = {}
    for j in range(max_h):
        a_j = win["action"][:, t0 + j, :]
        h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)
        base_s = state_hat.base_state_token(length_scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            wm_out = wav.forward_wm_step(kappa_b, h_old, h_rec, base_s, a_j, denormalize=True, return_sysid=False)
        state_hat = integrate_state(state_hat, wm_out["delta"].float(), slot_mask)
        obs_hist = torch.cat((obs_hist[:, 1:], state_hat.proprio_obs().unsqueeze(1)), dim=1)
        act_hist = torch.cat((act_hist[:, 1:], a_j.unsqueeze(1)), dim=1)

        k = j + 1
        if k in horizons:
            s_true = WAVState.unpack_vector(win["state_vec"][:, t0 + k, :])
            # Compare active joint pos, joint vel, z, lin vel, ang vel, projected gravity
            pred_v = torch.cat(
                (
                    state_hat.q * slot_mask,
                    state_hat.qd * slot_mask,
                    state_hat.root_pos[:, 2:3],
                    state_hat.root_lin_vel,
                    state_hat.root_ang_vel,
                    state_hat.projected_gravity(),
                ),
                dim=-1,
            )
            true_v = torch.cat(
                (
                    s_true.q * slot_mask,
                    s_true.qd * slot_mask,
                    s_true.root_pos[:, 2:3],
                    s_true.root_lin_vel,
                    s_true.root_ang_vel,
                    s_true.projected_gravity(),
                ),
                dim=-1,
            )
            mse_sum = ((pred_v - true_v) ** 2).sum()
            var_sum = ((true_v - true_v.mean(dim=0, keepdim=True)) ** 2).sum().clamp(min=1e-6)
            out[f"nse_{k}"] = float((mse_sum / var_sum).item())
            # Active joint angle RMSE (rad)
            q_err_sq = (((state_hat.q - s_true.q) ** 2) * slot_mask).sum(dim=-1) / slot_mask.sum().clamp(min=1.0)
            out[f"q_rmse_{k}"] = float(torch.sqrt(q_err_sq.mean()).item())
            leg_mask = slot_mask[:12]
            leg_sq = (((state_hat.q[:, :12] - s_true.q[:, :12]) ** 2) * leg_mask).sum(dim=-1) / leg_mask.sum().clamp(min=1.0)
            out[f"leg_rmse_{k}"] = float(torch.sqrt(leg_sq.mean()).item())
    return out


def _calibrate_delta_stats(
    wav: WAVTransformer,
    buf: GPURingBuffer,
    slot_mask: torch.Tensor,
    world_size: int,
    num_samples: int = 2048,
) -> None:
    """Compute initial 1-step delta mean/std from real transitions and sync across ranks."""
    win = buf.sample_windows(batch_size=num_samples, hist_len=50, horizon=1)
    assert win is not None, "Buffer too small to calibrate delta stats"
    s0 = WAVState.unpack_vector(win["state_vec"][:, 49, :])
    s1 = WAVState.unpack_vector(win["state_vec"][:, 50, :])
    deltas = compute_state_delta(s0, s1, slot_mask)  # (N, 74)
    mean = deltas.mean(dim=0)
    var = deltas.var(dim=0, unbiased=False)
    if world_size > 1:
        dist.all_reduce(mean, op=dist.ReduceOp.SUM)
        mean.div_(float(world_size))
        dist.all_reduce(var, op=dist.ReduceOp.SUM)
        var.div_(float(world_size))
    std = torch.sqrt(var.clamp(min=1e-4))
    # Set floor on std so absent/quiet dimensions never explode gradients
    std = std.clamp(min=0.02)
    wav.delta_mean.copy_(mean)
    wav.delta_std.copy_(std)


def _broadcast_model(wav: WAVTransformer) -> None:
    for p in wav.parameters():
        dist.broadcast(p.data, src=0)
    for b in wav.buffers():
        dist.broadcast(b.data, src=0)


def train_wav(cfg: PretrainConfig) -> str:
    """Run single-GPU or multi-GPU DDP WAV pretraining and return best checkpoint path."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(cfg.seed + rank * 17)
    os.makedirs(cfg.save_dir, exist_ok=True)

    # Build per-rank embodiment rotation schedule
    zoo_schedule: list[str] | None = None
    zoo_epoch_idx = 0
    pm_bridge_cached: Optional[PartyMimicExternalBridge] = None
    adam_env_cached: Optional[AdamV2PretrainEnv] = None

    def _make_adam_env(seed_val: int) -> Tuple[AdamV2PretrainEnv, PartyMimicExternalBridge]:
        nonlocal adam_env_cached, pm_bridge_cached
        if adam_env_cached is None:
            adam_env_cached = AdamV2PretrainEnv(
                num_envs=cfg.num_envs_adam,
                device=device,
                max_clips=cfg.adam_max_clips,
                randomize_nominal_spec=True,
                seed=seed_val,
            )
            pm_bridge_cached = PartyMimicExternalBridge(
                ckpt_path=DEFAULT_ADAM_V2_CKPT,
                morph=adam_env_cached.nominal_morph,
                device=device,
            )
            pm_bridge_cached.configure_trainable(train_decoder_only=False)
            for p in pm_bridge_cached.parameters():
                p.requires_grad_(False)
        else:
            adam_env_cached.resample_nominal_spec()
            adam_env_cached.reset_all()
        assert pm_bridge_cached is not None
        return adam_env_cached, pm_bridge_cached

    if cfg.mode == "cross66":
        from ura.zoo import list_train_robots
        all_train_66 = list(list_train_robots())
        other_65 = [r for r in all_train_66 if r != "adam_v2"]
        # Deterministic shuffle of the 65 non-adam robots across epochs & ranks so every GPU sees diverse OEMs + procedural
        rng_sched = torch.Generator().manual_seed(cfg.seed + 777)
        perm = torch.randperm(len(other_65), generator=rng_sched).tolist()
        other_65 = [other_65[i] for i in perm]
        start_upd_est = 0
        if cfg.resume_ckpt is not None and os.path.exists(cfg.resume_ckpt):
            _ck_meta = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
            start_upd_est = int(_ck_meta.get("upd", 0))
            del _ck_meta
        rem_updates = max(1, cfg.total_updates - start_upd_est)
        n_epochs = max(1, (rem_updates + max(1, cfg.resample_spec_every) - 1) // max(1, cfg.resample_spec_every))
        # Build (n_epochs x world_size) matrix:
        # Rank 0 runs adam_v2 on alternating epochs (+ last epoch) so milestone evals land on adam_v2;
        # all remaining slots cycle cleanly through all 65 other training humanoids (guaranteeing 100% coverage of all 66!).
        total_slots = n_epochs * world_size
        if cfg.rotate_after_eval:
            rank0_adam_epochs = set(e for e in range(n_epochs) if e % 2 == 1 or e == n_epochs - 1)
        else:
            rank0_adam_epochs = set(e for e in range(n_epochs) if e % 2 == 0 or e == n_epochs - 1)
        ptr_other = 0
        per_rank_sched: list[list[str]] = [[] for _ in range(world_size)]
        for ep in range(n_epochs):
            for r_i in range(world_size):
                if r_i == 0 and ep in rank0_adam_epochs:
                    per_rank_sched[r_i].append("adam_v2")
                else:
                    per_rank_sched[r_i].append(other_65[ptr_other % len(other_65)])
                    ptr_other += 1
        zoo_schedule = per_rank_sched[rank]
        if rank == 0:
            uniq_used = sorted(set(r for row in per_rank_sched for r in row))
            print(
                f"[pretrain_wav cross66] n_epochs={n_epochs} world_size={world_size} "
                f"unique_train_robots_covered={len(uniq_used)}/{len(all_train_66)}",
                flush=True,
            )
        rid0 = zoo_schedule[0]
        if rid0 == "adam_v2":
            env, pm_bridge = _make_adam_env(cfg.seed + rank * 37)
        else:
            env = ZooRobotPretrainEnv(
                robot_id=rid0,
                num_envs=cfg.num_envs_zoo,
                device=device,
                max_lafan_clips=cfg.zoo_max_clips,
                randomize_nominal_spec=True,
                seed=cfg.seed + 2000 + rank * 37,
            )
            pm_bridge = None
    elif cfg.mode == "cross" and world_size >= 2:
        g1_ranks = max(1, world_size // 3)
        is_g1 = rank >= (world_size - g1_ranks)
        if is_g1:
            env = UnitreeG1PretrainEnv(
                num_envs=cfg.num_envs_g1,
                device=device,
                randomize_nominal_spec=True,
                seed=cfg.seed + 1000 + rank * 37,
            )
            pm_bridge = None
        else:
            env, pm_bridge = _make_adam_env(cfg.seed + rank * 37)
    else:
        is_g1 = (cfg.mode == "single" and cfg.robot_single == "unitree_g1")
        if is_g1:
            env = UnitreeG1PretrainEnv(
                num_envs=cfg.num_envs_g1,
                device=device,
                randomize_nominal_spec=True,
                seed=cfg.seed + 1000 + rank * 37,
            )
            pm_bridge = None
        else:
            env, pm_bridge = _make_adam_env(cfg.seed + rank * 37)

    start_upd = 0
    best_nse32 = float("inf")
    if cfg.resume_ckpt is not None:
        if not os.path.exists(cfg.resume_ckpt):
            raise FileNotFoundError(f"resume_ckpt not found: {cfg.resume_ckpt}")
        ck_res = torch.load(cfg.resume_ckpt, map_location=device, weights_only=False)
        wav_cfg = WAVConfig(**ck_res["wav_cfg"]) if "wav_cfg" in ck_res else WAVConfig()
        wav = WAVTransformer(wav_cfg).to(device)
        wav.load_state_dict(ck_res["state_dict"])
        start_upd = int(ck_res.get("upd", 0))
        best_nse32 = float(ck_res.get("best_nse32", float("inf")))
        if rank == 0:
            print(f"[pretrain_wav] Resumed weights from {cfg.resume_ckpt} at upd={start_upd} (prev best_nse32={best_nse32:.5f})", flush=True)
        del ck_res
    else:
        wav_cfg = WAVConfig()
        wav = WAVTransformer(wav_cfg).to(device)
    if world_size > 1:
        _broadcast_model(wav)

    lr_scale = cfg.lr_scale_override if cfg.lr_scale_override > 0 else math.sqrt(float(world_size))
    opt_wm = torch.optim.AdamW(
        list(wav.context_parameters())
        + list(wav.world_model_parameters())
        + list(wav.aux_sysid_parameters()),
        lr=cfg.lr_wm_base * lr_scale,
        weight_decay=cfg.weight_decay,
    )
    opt_act = torch.optim.AdamW(
        list(wav.action_parameters()),
        lr=cfg.lr_act_base * lr_scale,
        weight_decay=cfg.weight_decay,
    )
    opt_val = torch.optim.AdamW(
        list(wav.value_parameters()),
        lr=cfg.lr_val_base * lr_scale,
        weight_decay=cfg.weight_decay,
    )

    buf = GPURingBuffer(capacity=cfg.buffer_len, num_envs=env.num_envs, xi_dim=wav_cfg.xi_dim, device=device)
    rew_cfg = RewardConfig()

    # Maintain rolling 10-step WAV history for environments driven by WAV actor
    st0 = env.get_wav_state()
    obs_h10 = st0.proprio_obs().unsqueeze(1).repeat(1, 10, 1)
    act_h10 = torch.zeros((env.num_envs, 10, NUM_SLOTS), device=device)

    n_wav_envs = int(env.num_envs * cfg.wav_actor_env_frac)
    wav_env_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
    if n_wav_envs > 0:
        wav_env_mask[:n_wav_envs] = True

    @torch.no_grad()
    def collect_steps(n_steps: int, use_wav_actor: bool = True) -> None:
        nonlocal obs_h10, act_h10
        kappa_b = env.morph.kappa.unsqueeze(0).expand(env.num_envs, -1)
        for _ in range(n_steps):
            st = env.get_wav_state()
            o_t = st.proprio_obs()
            b_t = st.base_state_token(env.morph.length_scale)
            a_prev = env.a_prev_slot.clone()
            f_t = env.f.clone()
            xi_t = env.xi_hidden.clone()

            obs_h10 = torch.cat((obs_h10[:, 1:], o_t.unsqueeze(1)), dim=1)
            act_h10 = torch.cat((act_h10[:, 1:], a_prev.unsqueeze(1)), dim=1)

            # Behavior action + per-env random noise scale in [0, behavior_noise_max]
            noise_scale = torch.rand(env.num_envs, 1, device=device) * cfg.behavior_noise_max
            if pm_bridge is not None:
                pm_h, pm_g = env.get_pm_obs_and_goal()
                a_beh, _ = pm_bridge.forward_canonical(pm_h, pm_g, use_init_policy=True)
            else:
                a_beh = env.get_pd_ref_action_canonical(noise_std=0.0)
            a_beh = (a_beh + torch.randn_like(a_beh) * noise_scale) * env.morph.slot_mask.unsqueeze(0)

            if use_wav_actor and n_wav_envs > 0:
                ref_w = env.get_ref_window(f_t, st, deterministic=False)
                h_rec = torch.cat((obs_h10, act_h10), dim=-1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    a_wav = wav.forward_actor(kappa_b, h_rec, ref_w).float()
                a_wav = (a_wav + torch.randn_like(a_wav) * noise_scale) * env.morph.slot_mask.unsqueeze(0)
                a_act = torch.where(wav_env_mask.unsqueeze(-1), a_wav, a_beh)
            else:
                a_act = a_beh

            step_out = env.step_canonical(a_act)
            done = step_out["done"]
            buf.add_step(st, o_t, b_t, a_prev, a_act, xi_t, f_t, done)

            if done.any():
                ids = done.nonzero(as_tuple=False).squeeze(-1)
                env.reset_envs(ids)
                st_r = env.get_wav_state()
                obs_h10[ids] = st_r.proprio_obs()[ids].unsqueeze(1).expand(-1, 10, -1)
                act_h10[ids] = 0.0

    # 1. Warmup collection & delta stat calibration
    t_start = time.perf_counter()
    if rank == 0:
        print(
            f"[pretrain_wav] mode={cfg.mode} world_size={world_size} rank0_robot={env.robot_name} "
            f"params={wav.parameter_counts()['wav_total']/1e6:.2f}M total_updates={cfg.total_updates}",
            flush=True,
        )
    collect_steps(cfg.warmup_collect_steps, use_wav_actor=(start_upd >= 200))
    if cfg.resume_ckpt is None:
        _calibrate_delta_stats(wav, buf, env.morph.slot_mask, world_size)
    if world_size > 1:
        dist.barrier()

    best_ckpt_path = os.path.join(cfg.save_dir, "ckpt_best.pt")
    latest_ckpt_path = os.path.join(cfg.save_dir, "ckpt_latest.pt")
    history_log = []
    nan_skips = 0
    rem_total = max(1, cfg.total_updates - start_upd)

    for upd in range(start_upd + 1, cfg.total_updates + 1):
        # Periodically resample nominal physical spec cluster -> spans continuous kappa_r space
        if cfg.rotate_after_eval:
            do_rotate = (
                cfg.resample_spec_every > 0
                and upd > start_upd + 1
                and ((upd - start_upd - 1) % cfg.resample_spec_every == 0)
            )
        else:
            do_rotate = cfg.resample_spec_every > 0 and (upd % cfg.resample_spec_every == 0)
        if do_rotate:
            if zoo_schedule is not None:
                zoo_epoch_idx = min(zoo_epoch_idx + 1, len(zoo_schedule) - 1)
                next_rid = zoo_schedule[zoo_epoch_idx]
                if isinstance(env, ZooRobotPretrainEnv):
                    env.close()
                    del env
                    gc.collect()
                    torch.cuda.empty_cache()
                if next_rid == "adam_v2":
                    env, pm_bridge = _make_adam_env(cfg.seed + zoo_epoch_idx * 101 + rank * 37)
                else:
                    env = ZooRobotPretrainEnv(
                        robot_id=next_rid,
                        num_envs=cfg.num_envs_zoo,
                        device=device,
                        max_lafan_clips=cfg.zoo_max_clips,
                        randomize_nominal_spec=True,
                        seed=cfg.seed + 2000 + zoo_epoch_idx * 101 + rank * 37,
                    )
                    pm_bridge = None
                # Re-allocate ring buffer if num_envs changed (e.g. Adam 512 <-> Zoo 256)
                if buf.num_envs != env.num_envs:
                    buf = GPURingBuffer(capacity=cfg.buffer_len, num_envs=env.num_envs, xi_dim=wav_cfg.xi_dim, device=device)
                else:
                    buf.clear()
                n_wav_envs = int(env.num_envs * cfg.wav_actor_env_frac)
                wav_env_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
                if n_wav_envs > 0:
                    wav_env_mask[:n_wav_envs] = True
                if rank == 0:
                    print(f"[cross66 rotate @ upd {upd}] epoch={zoo_epoch_idx} rank0_robot={next_rid}", flush=True)
            else:
                env.resample_nominal_spec()
                buf.clear()
                env.reset_all()
            st_r = env.get_wav_state()
            obs_h10 = st_r.proprio_obs().unsqueeze(1).repeat(1, 10, 1)
            act_h10 = torch.zeros((env.num_envs, 10, NUM_SLOTS), device=device)
            collect_steps(max(90, cfg.warmup_collect_steps), use_wav_actor=(upd > 200))
            if world_size > 1:
                dist.barrier()

        # Collect fresh transitions
        collect_steps(cfg.collect_steps_per_update, use_wav_actor=(upd > 200))

        # Update cosine learning rates (SPEC.md §3.4: decay to 3% over first 78%)
        if cfg.resume_ckpt is not None:
            lr_mult = _resume_lr_mult(
                upd - start_upd - 1,
                rem_total,
                peak_mult=cfg.resume_lr_peak,
                warmup_steps=cfg.resume_warmup_steps,
            )
        else:
            lr_mult = _cosine_lr_mult(upd - 1, cfg.total_updates)
        for pg in opt_wm.param_groups:
            pg["lr"] = cfg.lr_wm_base * lr_scale * lr_mult
        for pg in opt_act.param_groups:
            pg["lr"] = cfg.lr_act_base * lr_scale * lr_mult
        for pg in opt_val.param_groups:
            pg["lr"] = cfg.lr_val_base * lr_scale * lr_mult

        # Progressive open-loop horizon warm-up for early stability (k=1 -> 4 -> 8)
        if upd <= cfg.k_warmup_1:
            k_curr = 1
        elif upd <= cfg.k_warmup_4:
            k_curr = min(4, cfg.wm_horizon)
        else:
            k_curr = cfg.wm_horizon

        # ---- Stage A: World-Model + Context + Aux SysID update (Eq. 2) ----
        wav.set_role_trainable(context=True, world_model=True, action=False, value=False, aux_sysid=True)
        wm_metrics_acc = {"wm_loss": 0.0, "wm_step1": 0.0, "sysid_loss": 0.0}
        gn_wm_acc = 0.0
        for _ in range(cfg.wm_steps_per_iter):
            win = buf.sample_windows(batch_size=cfg.wm_batch_size, hist_len=50, horizon=k_curr)
            if win is None:
                continue
            opt_wm.zero_grad(set_to_none=True)
            loss_wm, wm_m = _compute_wm_open_loop_loss(
                wav,
                win,
                env.morph.kappa,
                env.morph.slot_mask,
                env.morph.length_scale,
                k_steps=k_curr,
                beta_sysid=cfg.beta_sysid,
                use_bf16=cfg.use_bf16,
            )
            loss_wm.backward()
            gn_wm = _sync_clipped_grads(
                list(wav.context_parameters())
                + list(wav.world_model_parameters())
                + list(wav.aux_sysid_parameters()),
                cfg.grad_clip,
                world_size,
            )
            if math.isfinite(gn_wm):
                opt_wm.step()
                gn_wm_acc += gn_wm / float(cfg.wm_steps_per_iter)
            else:
                nan_skips += 1
                if rank == 0:
                    print(f"[WARN upd {upd}] non-finite WM grad_norm; skipped step (nan_skips={nan_skips})", flush=True)
            for k_m, v_m in wm_m.items():
                wm_metrics_acc[k_m] += v_m / float(cfg.wm_steps_per_iter)

        # ---- Stage B: Differentiable Imagination Policy (T=32) & Critic (TD(lambda=0.95)) ----
        imag_ret_val = 0.0
        val_loss_val = 0.0
        gn_act_val = 0.0
        gn_val_val = 0.0
        if upd >= cfg.imag_start_upd and ((upd - cfg.imag_start_upd) % max(1, cfg.imag_every) == 0):
            for _ in range(cfg.imag_steps_per_iter):
                wav.set_role_trainable(context=False, world_model=False, action=True, value=False, aux_sysid=False)
                win_im = buf.sample_windows(batch_size=cfg.imag_batch_size, hist_len=50, horizon=1)
                if win_im is None:
                    continue
                B_im = win_im["state_vec"].shape[0]
                t0 = 49
                obs_hist = win_im["obs"][:, :50, :]
                act_hist = win_im["a_prev"][:, :50, :]
                state = WAVState.unpack_vector(win_im["state_vec"][:, t0, :])
                a_prev = win_im["a_prev"][:, t0, :]
                f0 = win_im["frame_idx"][:, t0]
                c_end = env.clip_end[env.clip_id_of_frame[f0]]
                kappa_b = env.morph.kappa.unsqueeze(0).expand(B_im, -1)

                rewards_l, dones_l, clip_end_l = [], [], []
                val_inputs_l = []  # detached features for critic TD(lambda) update
                v_steps_l = []

                opt_act.zero_grad(set_to_none=True)
                for step_t in range(cfg.imag_horizon):
                    ft = torch.minimum(f0 + step_t, c_end)
                    ref_w = env.get_ref_window(ft, state, deterministic=False)
                    h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)

                    # Imagination state noise on base_state (0.01m height, 0.05m/s lin vel)
                    base_s = state.base_state_token(env.morph.length_scale)
                    if cfg.imag_height_noise > 0.0 or cfg.imag_vel_noise > 0.0:
                        noise_s = torch.zeros_like(base_s)
                        noise_s[:, 0] = torch.randn(B_im, device=device) * (cfg.imag_height_noise / env.morph.length_scale)
                        noise_s[:, 1:4] = torch.randn(B_im, 3, device=device) * (cfg.imag_vel_noise / env.morph.length_scale)
                        base_s_noisy = base_s + noise_s
                    else:
                        base_s_noisy = base_s

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                        a_t = wav.forward_actor(kappa_b, h_rec, ref_w).float()
                    if cfg.imag_action_noise > 0.0:
                        a_t = (a_t + torch.randn_like(a_t) * cfg.imag_action_noise) * env.morph.slot_mask.unsqueeze(0)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                        wm_ctx = wav.encode_wm_context(kappa_b, h_old, h_rec, base_s_noisy)
                        delta = wav.predict_delta_from_cache(wm_ctx, a_t, denormalize=True).float()
                        h_old_p = wm_ctx["h_old_pooled"].float()
                        m_sum = wm_ctx["morph_summary"].float()
                        v_curr = wav.forward_value(h_old_p, state.proprio_obs(), base_s, ref_w, m_sum).float()

                    val_inputs_l.append(
                        (h_old_p.detach(), state.proprio_obs().detach(), base_s.detach(), ref_w.detach(), m_sum.detach())
                    )
                    v_steps_l.append(v_curr.detach())

                    next_state = integrate_state(state, delta, env.morph.slot_mask)
                    ft1 = torch.minimum(f0 + step_t + 1, c_end)
                    bp, bq, _, bv, bw = env.fk.forward_state_with_vel(next_state)
                    ref_bp, ref_bq, ref_bv, ref_bw = env.get_ref_step_targets(ft1)
                    r_t, d_t, _ = compute_tracking_reward_and_done(
                        bp, bq, bv, bw,
                        ref_bp, ref_bq, ref_bv, ref_bw,
                        next_state.q, env.morph.q_lo_slot, env.morph.q_hi_slot,
                        a_t, a_prev, env.morph.slot_mask,
                        length_scale=env.morph.length_scale,
                        cfg=rew_cfg,
                    )
                    rewards_l.append(r_t)
                    dones_l.append(d_t)
                    clip_end_l.append((f0 + step_t + 1) >= c_end)

                    state = next_state
                    a_prev = a_t
                    obs_hist = torch.cat((obs_hist[:, 1:], state.proprio_obs().unsqueeze(1)), dim=1)
                    act_hist = torch.cat((act_hist[:, 1:], a_t.unsqueeze(1)), dim=1)

                # Terminal value bootstrap V(s_hat_T) (differentiable w.r.t. s_hat_T!)
                fT = torch.minimum(f0 + cfg.imag_horizon, c_end)
                ref_w_T = env.get_ref_window(fT, state, deterministic=False)
                h_old_T, h_rec_T, _, _ = build_history_tokens(obs_hist, act_hist)
                base_s_T = state.base_state_token(env.morph.length_scale)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                    wm_ctx_T = wav.encode_wm_context(kappa_b, h_old_T, h_rec_T, base_s_T)
                    v_T = wav.forward_value(
                        wm_ctx_T["h_old_pooled"].float(),
                        state.proprio_obs(),
                        base_s_T,
                        ref_w_T,
                        wm_ctx_T["morph_summary"].float(),
                    ).float()

                rewards = torch.stack(rewards_l, dim=0)
                dones = torch.stack(dones_l, dim=0)
                clip_end_m = torch.stack(clip_end_l, dim=0)
                v_steps = torch.stack(v_steps_l, dim=0)
                v_next_steps = torch.cat((v_steps[1:], v_T.detach().unsqueeze(0)), dim=0)

                J, _, _ = compute_imagined_return(
                    rewards, dones, v_bootstrap=v_T, gamma=rew_cfg.gamma,
                    clip_end_mask=clip_end_m, v_steps=v_next_steps,
                )
                loss_act = -J.mean()
                loss_act.backward()
                gn_act = _sync_clipped_grads(wav.action_parameters(), cfg.grad_clip, world_size)
                if math.isfinite(gn_act):
                    opt_act.step()
                    gn_act_val = gn_act
                else:
                    nan_skips += 1
                    if rank == 0:
                        print(f"[WARN upd {upd}] non-finite ACT grad_norm; skipped step (nan_skips={nan_skips})", flush=True)
                imag_ret_val = float(J.mean().detach().item())

                # Critic update via TD(lambda=0.95) on detached imagined states
                wav.set_role_trainable(context=False, world_model=False, action=False, value=True, aux_sysid=False)
                opt_val.zero_grad(set_to_none=True)
                td_targets = compute_td_lambda_targets(
                    rewards.detach(), dones.detach(), v_steps, v_T.detach(),
                    gamma=rew_cfg.gamma, td_lambda=rew_cfg.td_lambda,
                )
                T_v = len(val_inputs_l)
                B_v = val_inputs_l[0][0].shape[0]
                v_cat_args = [
                    torch.cat([inp[i] for inp in val_inputs_l], dim=0)
                    for i in range(5)
                ]
                v_preds = wav.forward_value(*v_cat_args).view(T_v, B_v)
                loss_val = F.mse_loss(v_preds, td_targets)
                loss_val.backward()
                gn_val = _sync_clipped_grads(wav.value_parameters(), cfg.grad_clip, world_size)
                if math.isfinite(gn_val):
                    opt_val.step()
                    gn_val_val = gn_val
                else:
                    nan_skips += 1
                    if rank == 0:
                        print(f"[WARN upd {upd}] non-finite VAL grad_norm; skipped step (nan_skips={nan_skips})", flush=True)
                val_loss_val = float(loss_val.detach().item())

        # Logging & periodic evaluation
        is_milestone = cfg.milestone_every > 0 and (upd % cfg.milestone_every == 0)
        if upd % cfg.log_every == 0 or upd == start_upd + 1 or upd == cfg.total_updates or is_milestone:
            elapsed = time.perf_counter() - t_start
            eval_m = {}
            if upd % cfg.eval_every == 0 or upd == start_upd + 1 or upd == cfg.total_updates or is_milestone:
                eval_m = evaluate_open_loop_nse(
                    wav, buf, env.morph.kappa, env.morph.slot_mask, env.morph.length_scale,
                    horizons=(1, 8, 32), batch_size=128, use_bf16=cfg.use_bf16,
                )
            if rank == 0:
                rec = {
                    "upd": upd,
                    "elapsed_s": round(elapsed, 1),
                    "lr_mult": round(lr_mult, 4),
                    "k": k_curr,
                    **{k: round(v, 5) for k, v in wm_metrics_acc.items()},
                    "imag_J": round(imag_ret_val, 3),
                    "val_loss": round(val_loss_val, 4),
                    "gn_wm": round(gn_wm_acc, 3),
                    "gn_act": round(gn_act_val, 3),
                    "gn_val": round(gn_val_val, 3),
                    "nan_skips": nan_skips,
                    **{k: round(v, 5) for k, v in eval_m.items()},
                }
                history_log.append(rec)
                print(f"[upd {upd:5d}/{cfg.total_updates}] {rec}", flush=True)

                if "nse_32" in eval_m and math.isfinite(eval_m["nse_32"]) and eval_m["nse_32"] < best_nse32:
                    best_nse32 = eval_m["nse_32"]
                    torch.save(
                        {
                            "wav_cfg": asdict(wav_cfg),
                            "pretrain_cfg": asdict(cfg),
                            "state_dict": wav.state_dict(),
                            "upd": upd,
                            "best_nse32": best_nse32,
                            "eval_metrics": eval_m,
                        },
                        best_ckpt_path,
                    )

        if rank == 0 and upd == 800:
            torch.save(
                {"wav_cfg": asdict(wav_cfg), "pretrain_cfg": asdict(cfg), "state_dict": wav.state_dict(), "upd": upd, "best_nse32": best_nse32},
                os.path.join(cfg.save_dir, "ckpt_upd800.pt"),
            )
        if rank == 0 and is_milestone:
            ms_path = os.path.join(cfg.save_dir, f"ckpt_{upd}.pt")
            torch.save(
                {
                    "wav_cfg": asdict(wav_cfg),
                    "pretrain_cfg": asdict(cfg),
                    "state_dict": wav.state_dict(),
                    "upd": upd,
                    "best_nse32": best_nse32,
                    "eval_metrics": eval_m,
                },
                ms_path,
            )
            print(f"[milestone saved] {ms_path}", flush=True)
        if rank == 0 and (upd % cfg.save_every == 0 or upd == cfg.total_updates or is_milestone):
            torch.save(
                {
                    "wav_cfg": asdict(wav_cfg),
                    "pretrain_cfg": asdict(cfg),
                    "state_dict": wav.state_dict(),
                    "upd": upd,
                    "best_nse32": best_nse32,
                },
                latest_ckpt_path,
            )
            with open(os.path.join(cfg.save_dir, "train_log.json"), "w") as f:
                json.dump(history_log, f, indent=2)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    return best_ckpt_path if os.path.exists(best_ckpt_path) else latest_ckpt_path
