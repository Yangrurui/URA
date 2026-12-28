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
import torch.nn.functional as F

from ura.interfaces import (
    BASE_STATE_DIM,
    NUM_SLOTS,
    OBS_DIM,
    STATE_VEC_DIM,
    WAVState,
    compute_state_delta,
)
from ura.model import (
    DEFAULT_ADAM_V2_CKPT,
    PartyMimicExternalBridge,
    RewardConfig,
    WAVTransformer,
)
from ura.reference import ActorHistory
from ura.graph import BackwardReplay
from ura.model.imagination import critic_loss, imagine
from ura.model.rollout import open_loop, prediction_loss, prediction_metrics, training_window
from ura.paths import PATHS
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
    save_dir: str = str(PATHS.default_pretrain_dir)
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

    def rotate(self, env, resample):
        """Discard the previous dynamics even when the new robot has the same width."""
        if resample:
            env.resample_nominal_spec()
            env.reset_all()
        if self.num_envs != env.num_envs:
            return GPURingBuffer(self.cap, env.num_envs, self.xi.size(-1), self.device)
        self.clear()
        return self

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
        if min(batch_size, hist_len, horizon) < 1:
            raise ValueError("Batch size, history and horizon must be positive")
        need = hist_len + horizon
        if self.size <= horizon:
            return None
        first = (self.ptr - self.size) % self.cap
        chron_to_phys = (torch.arange(self.size, device=self.device) + first) % self.cap
        ages = self.ep_age[chron_to_phys]
        c_end_min = need - 1
        valid_coords = (ages[c_end_min:] >= need).nonzero()
        if len(valid_coords) < 64:
            c_end_min = horizon
            valid_coords = (ages[horizon:] > horizon).nonzero()
        if not len(valid_coords):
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

        columns = ("state_vec", "obs", "base_state", "a_prev", "action", "frame_idx")
        batch = {key: getattr(self, key)[phys_win, env_exp] for key in columns}
        batch["xi"] = self.xi[phys_win[:, hist_len - 1], env_idx]
        return batch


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


def _all_ready(ready, device, world_size):
    """A rank with no valid windows must also stop its peers before backward."""
    if world_size == 1:
        return ready
    flag = torch.tensor(int(ready), device=device, dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag)


def _sync_clipped_grads(params, max_norm: float, world_size: int) -> float:
    """Clip locally then equally average. Never reduce different layouts across ranks."""
    params = list(params)
    if not params:
        return 0.0
    active = [p.requires_grad and p.grad is not None for p in params]
    grads = [p.grad for p, used in zip(params, active) if used]
    norm = torch.nn.utils.clip_grad_norm_([p for p, used in zip(params, active) if used], max_norm)
    if not grads and params:
        norm = params[0].new_zeros(())
    valid = torch.isfinite(norm)
    if world_size > 1:
        # A count of 1..world_size-1 means this parameter is missing on a peer.
        flags = torch.tensor(active, device=params[0].device, dtype=torch.int32)
        flags = torch.cat((flags, valid.int().view(1)))
        dist.all_reduce(flags)
        valid = (flags[-1] == world_size) & ((flags == 0) | (flags == world_size)).all()
    if not valid:
        for g in grads:
            g.zero_()
        return float("nan")
    if world_size > 1 and grads:
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat.div_(world_size)
        torch._foreach_copy_(grads, torch._utils._unflatten_dense_tensors(flat, grads))
    return float(norm)


def _actor_windows(wav, buf, cfg, world_size):
    """The critic freezes the actor. Restore the actor on every inner update."""
    for _ in range(cfg.imag_steps_per_iter):
        window = buf.sample_windows(batch_size=cfg.imag_batch_size, hist_len=50, horizon=1)
        if _all_ready(window is not None, buf.device, world_size):
            wav.set_role_trainable(context=False, world_model=False, action=True, value=False, aux_sysid=False)
            yield window


def _compute_wm_open_loop_loss(
    wav: WAVTransformer,
    win: Dict[str, torch.Tensor],
    kappa_r: torch.Tensor,
    slot_mask: torch.Tensor,
    length_scale: float,
    k_steps: int,
    beta_sysid: float = 0.1,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute k-step open-loop world-model prediction loss + optional auxiliary SysID loss (Eq. 2)."""
    batch = training_window(win, k_steps)
    loss, first, initial = prediction_loss(wav, batch, kappa_r, slot_mask, length_scale, use_bf16)
    auxiliary = loss.new_zeros(())
    if beta_sysid > 0:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            predicted = wav.aux_sysid_head(initial)
        auxiliary = F.mse_loss(predicted.float(), win["xi"])
    return loss + beta_sysid * auxiliary, torch.stack((loss, first, auxiliary)).detach()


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

    batch = training_window(win, max_h)
    predicted = open_loop(wav, batch, kappa_r, slot_mask, length_scale, use_bf16)
    return prediction_metrics(predicted, batch, slot_mask, horizons)


def _calibrate_delta_stats(
    wav: WAVTransformer,
    buf: GPURingBuffer,
    slot_mask: torch.Tensor,
    world_size: int,
    num_samples: int = 2048,
) -> None:
    """Compute initial 1-step delta mean/std from real transitions and sync across ranks."""
    win = buf.sample_windows(batch_size=num_samples, hist_len=50, horizon=1)
    if not _all_ready(win is not None, buf.device, world_size):
        raise ValueError("All ranks need a transition to calibrate delta stats")
    s0 = WAVState.unpack_vector(win["state_vec"][:, 49, :])
    s1 = WAVState.unpack_vector(win["state_vec"][:, 50, :])
    deltas = compute_state_delta(s0, s1, slot_mask)  # (N, 74)
    mean = deltas.mean(dim=0)
    if world_size > 1:
        dist.all_reduce(mean, op=dist.ReduceOp.SUM)
        mean.div_(float(world_size))
    # Equal-sized batches on every rank. Include the between-robot variance.
    var = (deltas - mean).square().mean(dim=0)
    if world_size > 1:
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


def _zoo_schedule(robots, epochs, world_size, seed, after_eval):
    """Cycle a shared permutation, reserving alternating and final evaluations for Adam."""
    from itertools import cycle

    pool = [r for r in robots if r != "adam_v2"]
    rng = torch.Generator().manual_seed(seed + 777)
    others = cycle(pool[i] for i in torch.randperm(len(pool), generator=rng).tolist())
    schedule = [[] for _ in range(world_size)]
    for epoch in range(epochs):
        on_adam = epoch % 2 == int(after_eval) or epoch == epochs - 1
        for rank, row in enumerate(schedule):
            row.append("adam_v2" if rank == 0 and on_adam else next(others))
    return schedule


def _rotations(start, stop, stride, after_eval):
    """Absolute boundaries for legacy runs, relative after-evaluation boundaries for resume."""
    if stride <= 0:
        return range(0)
    first = start + 1 + stride if after_eval else (start // stride + 1) * stride
    return range(first, stop + 1, stride)


def train_wav(cfg: PretrainConfig) -> str:
    """Run single-GPU or multi-GPU DDP WAV pretraining and return best checkpoint path."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    checkpoint = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False) if cfg.resume_ckpt else {}
    start_upd = int(checkpoint.get("upd", 0))
    if cfg.total_updates <= start_upd:
        raise ValueError(f"total_updates must exceed the starting update {start_upd}")
    rotations = _rotations(start_upd, cfg.total_updates, cfg.resample_spec_every, cfg.rotate_after_eval)
    best_nse32 = float(checkpoint.get("best_nse32", float("inf")))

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

    def make_zoo(robot_id, epoch):
        seed = cfg.seed + epoch * 101 + rank * 37
        if robot_id == "adam_v2":
            return _make_adam_env(seed)
        return ZooRobotPretrainEnv(
            robot_id=robot_id, num_envs=cfg.num_envs_zoo, device=device, max_lafan_clips=cfg.zoo_max_clips,
            randomize_nominal_spec=True, seed=seed + 2000,
        ), None

    single_g1 = cfg.mode == "single" and cfg.robot_single == "unitree_g1"
    cross_g1 = cfg.mode == "cross" and world_size >= 2 and rank >= world_size - max(1, world_size // 3)
    if cfg.mode == "cross66":
        from ura.zoo import list_train_robots

        robots = list(list_train_robots())
        epochs = 1 + len(rotations)
        schedule = _zoo_schedule(robots, epochs, world_size, cfg.seed, cfg.rotate_after_eval)
        zoo_schedule = schedule[rank]
        if rank == 0:
            covered = {rid for row in schedule for rid in row}
            print(f"[pretrain_wav cross66] n_epochs={epochs} world_size={world_size} "
                  f"unique_train_robots_covered={len(covered)}/{len(robots)}", flush=True)
        env, pm_bridge = make_zoo(zoo_schedule[0], 0)
    elif single_g1 or cross_g1:
        env = UnitreeG1PretrainEnv(
            num_envs=cfg.num_envs_g1, device=device, randomize_nominal_spec=True, seed=cfg.seed + 1000 + rank * 37,
        )
        pm_bridge = None
    else:
        env, pm_bridge = _make_adam_env(cfg.seed + rank * 37)

    if cfg.resume_ckpt is not None:
        wav = WAVTransformer.from_checkpoint(checkpoint, device)
        if rank == 0:
            print(f"[pretrain_wav] Resumed weights from {cfg.resume_ckpt} at upd={start_upd} "
                  f"(prev best_nse32={best_nse32:.5f})", flush=True)
    else:
        wav = WAVTransformer().to(device)
    del checkpoint
    wav_cfg = wav.cfg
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

    history = ActorHistory(env.get_wav_state().proprio_obs())

    @torch.no_grad()
    def collect_steps(n_steps: int, use_wav_actor: bool = True) -> None:
        n_wav = int(env.num_envs * cfg.wav_actor_env_frac) if use_wav_actor else 0
        use_policy = torch.arange(env.num_envs, device=device)[:, None] < n_wav
        st = env.get_wav_state()
        for _ in range(n_steps):
            o_t = st.proprio_obs()
            b_t = st.base_state_token(env.morph.length_scale)
            a_prev = env.a_prev_slot.clone()
            f_t = env.f.clone()
            xi_t = env.xi_hidden.clone()

            # Behavior action + per-env random noise scale in [0, behavior_noise_max]
            noise_scale = torch.rand(env.num_envs, 1, device=device) * cfg.behavior_noise_max
            if pm_bridge is not None:
                pm_h, pm_g = env.get_pm_obs_and_goal()
                a_beh, _ = pm_bridge.forward_canonical(pm_h, pm_g, use_init_policy=True)
            else:
                a_beh = env.get_pd_ref_action_canonical(noise_std=0.0)
            a_beh = (a_beh + torch.randn_like(a_beh) * noise_scale) * env.morph.slot_mask.unsqueeze(0)

            if n_wav > 0:
                a_wav = history.predict(wav, env.reference, f_t, env.clip_id_of_frame[f_t], st, env.morph,
                                        cfg.use_bf16, deterministic=False)
                a_wav = (a_wav + torch.randn_like(a_wav) * noise_scale) * env.morph.slot_mask.unsqueeze(0)
                a_act = torch.where(use_policy, a_wav, a_beh)
            else:
                a_act = a_beh

            step_out = env.step_canonical(a_act)
            done = step_out["done"]
            buf.add_step(st, o_t, b_t, a_prev, a_act, xi_t, f_t, done)

            ids = done.nonzero().flatten()
            st = step_out["state"]
            if len(ids):
                env.reset_envs(ids)
                st = env.get_wav_state()
            history.update(st.proprio_obs(), env.a_prev_slot, ids)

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

    def save_checkpoint(path, update, **extras):
        payload = dict(wav_cfg=asdict(wav_cfg), pretrain_cfg=asdict(cfg), state_dict=wav.state_dict(),
                       upd=update, best_nse32=best_nse32, **extras)
        torch.save(payload, path)

    def wm_backward(batch):
        morph = env.morph
        loss, metrics = _compute_wm_open_loop_loss(
            wav, batch, morph.kappa, morph.slot_mask, morph.length_scale,
            batch["obs"].size(1) - 50, cfg.beta_sysid, cfg.use_bf16,
        )
        loss.backward()
        return metrics

    def actor_backward(starts):
        objective, _, critic = imagine(wav, env, env.fk, starts, cfg, rew_cfg, pretraining=True)
        (-objective.mean()).backward()
        return objective.detach(), critic

    def apply_update(optimizer, label):
        nonlocal nan_skips
        norm = _sync_clipped_grads(optimizer.param_groups[0]["params"], cfg.grad_clip, world_size)
        if math.isfinite(norm):
            optimizer.step()
            return norm
        nan_skips += 1
        if rank == 0:
            print(f"[WARN upd {upd}] invalid {label} gradients, step skipped (nan_skips={nan_skips})", flush=True)
        return 0.

    wm_graph, act_graph = BackwardReplay(), BackwardReplay()
    previous_horizon = None
    for upd in range(start_upd + 1, cfg.total_updates + 1):
        # Periodically resample nominal physical spec cluster -> spans continuous kappa_r space
        if upd in rotations:
            # Captured constants are valid for exactly one physical specification.
            wm_graph, act_graph = BackwardReplay(), BackwardReplay()
            if zoo_schedule is not None:
                zoo_epoch_idx += 1
                next_rid = zoo_schedule[zoo_epoch_idx]
                if isinstance(env, ZooRobotPretrainEnv):
                    env.close()
                    del env
                    gc.collect()
                    torch.cuda.empty_cache()
                env, pm_bridge = make_zoo(next_rid, zoo_epoch_idx)
                if rank == 0:
                    print(f"[cross66 rotate @ upd {upd}] epoch={zoo_epoch_idx} rank0_robot={next_rid}", flush=True)
            buf = buf.rotate(env, resample=zoo_schedule is None)
            history = ActorHistory(env.get_wav_state().proprio_obs())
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
        for optimizer, rate in ((opt_wm, cfg.lr_wm_base), (opt_act, cfg.lr_act_base), (opt_val, cfg.lr_val_base)):
            optimizer.param_groups[0]["lr"] = rate * lr_scale * lr_mult

        # Progressive open-loop horizon warm-up for early stability (k=1 -> 4 -> 8)
        if upd <= cfg.k_warmup_1:
            k_curr = 1
        elif upd <= cfg.k_warmup_4:
            k_curr = min(4, cfg.wm_horizon)
        else:
            k_curr = cfg.wm_horizon

        if k_curr != previous_horizon:
            previous_horizon = k_curr
            wm_graph = BackwardReplay()

        # ---- Stage A: World-Model + Context + Aux SysID update (Eq. 2) ----
        wav.set_role_trainable(context=True, world_model=True, action=False, value=False, aux_sysid=True)
        wm_metrics_acc = {"wm_loss": 0.0, "wm_step1": 0.0, "sysid_loss": 0.0}
        gn_wm_acc = 0.0
        for _ in range(cfg.wm_steps_per_iter):
            win = buf.sample_windows(batch_size=cfg.wm_batch_size, hist_len=50, horizon=k_curr)
            if not _all_ready(win is not None, device, world_size):
                continue
            opt_wm.zero_grad(set_to_none=True)
            metrics = wm_graph(wm_backward, win, opt_wm.param_groups[0]["params"])
            gn_wm_acc += apply_update(opt_wm, "WM") / cfg.wm_steps_per_iter
            for key, value in zip(wm_metrics_acc, metrics.tolist()):
                wm_metrics_acc[key] += value / cfg.wm_steps_per_iter

        # ---- Stage B: Differentiable Imagination Policy (T=32) & Critic (TD(lambda=0.95)) ----
        imag_ret_val = 0.0
        val_loss_val = 0.0
        gn_act_val = 0.0
        gn_val_val = 0.0
        if upd >= cfg.imag_start_upd and ((upd - cfg.imag_start_upd) % max(1, cfg.imag_every) == 0):
            for win_im in _actor_windows(wav, buf, cfg, world_size):
                starts = training_window(win_im, 1)
                frame = win_im["frame_idx"][:, 49]
                starts.update(frame_idx=frame, clip_id=env.clip_id_of_frame[frame], a_prev_0=win_im["a_prev"][:, 49])
                opt_act.zero_grad(set_to_none=True)
                objective, critic = act_graph(actor_backward, starts, opt_act.param_groups[0]["params"])
                gn_act_val = apply_update(opt_act, "ACT")
                imag_ret_val = objective.mean().item()

                # Critic update via TD(lambda=0.95) on detached imagined states
                wav.set_role_trainable(context=False, world_model=False, action=False, value=True, aux_sysid=False)
                opt_val.zero_grad(set_to_none=True)
                loss_val = critic_loss(wav, critic, pretraining=True)
                loss_val.backward()
                gn_val_val = apply_update(opt_val, "VAL")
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
                    save_checkpoint(best_ckpt_path, upd, eval_metrics=eval_m)

        if rank != 0:
            continue
        if upd == 800:
            save_checkpoint(os.path.join(cfg.save_dir, "ckpt_upd800.pt"), upd)
        if is_milestone:
            ms_path = os.path.join(cfg.save_dir, f"ckpt_{upd}.pt")
            save_checkpoint(ms_path, upd, eval_metrics=eval_m)
            print(f"[milestone saved] {ms_path}", flush=True)
        if upd % cfg.save_every == 0 or upd == cfg.total_updates or is_milestone:
            save_checkpoint(latest_ckpt_path, upd)
            with open(os.path.join(cfg.save_dir, "train_log.json"), "w") as f:
                json.dump(history_log, f, indent=2)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    return best_ckpt_path if os.path.exists(best_ckpt_path) else latest_ckpt_path
