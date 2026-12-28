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
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ura import _rotations
from ura.adapt.collection import ActorHistory, EpisodeWriter
from ura.bench.collector import rollout_plan
from ura.bench.evaluation import evaluate_blackbox
from ura.bench.clips import ClipSpec, get_suite_clips
from ura.bench.metrics import SuiteMetrics
from ura.bench.mismatch_env import AdamGeometry, BlackBoxTargetEnv
from ura.fk import DifferentiableFK
from ura.interfaces import WAVState, compute_state_delta
from ura.model import _bf16
from ura.model import DEFAULT_ADAM_V2_CKPT, PartyMimicExternalBridge, RewardConfig, WAVTransformer
from ura.graph import BackwardReplay, ForwardReplay
from ura.model.imagination import critic_loss, encode_pm_motion, imagine
from ura.model.rollout import open_loop, prediction_loss, prediction_metrics
from ura.paths import PATHS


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
    save_dir: str = str(PATHS.default_adapt_dir)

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
        self.total_steps: int = 0  # Stored rows, including terminal states (legacy API).
        self._flat = {}
        self._windows = {}

    @property
    def transition_count(self):
        return self.total_steps - len(self.episodes)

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
        fields = dict(
            state_vec=state_vecs, obs=obs, base_state=base_states, a_prev=a_prevs,
            action=actions, pm_obs=pm_obs, frame_idx=frame_idxs, clip_id=clip_ids,
        )
        if any(len(x) != L for x in fields.values()):
            raise ValueError("Episode fields must have identical lengths")
        # A logger may reuse its sensor tensors. Both packed and unpacked data
        # must keep the snapshot taken when this episode was added.
        snapshot = {k: x.detach().to(self.device, copy=True) for k, x in fields.items()}
        self._flat.clear()
        self._windows.clear()
        self.episodes.append(snapshot)
        self.total_steps += L

    def _pack(self):
        """Concatenate once per collection round. Never sample across adjacent episodes."""
        if not self._flat:
            self._flat = {k: torch.cat([ep[k] for ep in self.episodes]) for k in self.episodes[0]}
            self._lengths = [len(ep["state_vec"]) for ep in self.episodes]
            lengths = torch.tensor(self._lengths, device=self.device)
            self._starts = lengths.cumsum(0) - lengths
        return self._flat

    def _sample(self, batch_size, hist_len, horizon, pm_hist_len=0):
        if batch_size <= 0 or hist_len <= 0 or horizon < 0 or pm_hist_len < 0:
            raise ValueError("Expected positive batch and history lengths and non-negative horizon")
        if not self.episodes:
            return None
        data = self._pack()
        if horizon not in self._windows:
            # Preserve the original length weighting and sampling stream. Imagination (h=0)
            # excludes the terminal row. For WM the last state may be the final target.
            ids = [i for i, n in enumerate(self._lengths) if n > horizon]
            weights = [max(1, self._lengths[i] - horizon - 1) for i in ids]
            self._windows[horizon] = ids, torch.tensor(weights, device=self.device, dtype=torch.float32)
        ids, weights = self._windows[horizon]
        if not ids:
            return None
        chosen = torch.multinomial(weights, batch_size, replacement=True).tolist()
        episodes = [ids[j] for j in chosen]
        offsets = [torch.randint(self._lengths[i] - max(1, horizon), (1,)) for i in episodes]
        start = self._starts[torch.tensor(episodes, device=self.device)]
        anchor = start + torch.cat(offsets).to(self.device)
        rel = torch.arange(1 - max(hist_len, pm_hist_len), 1, device=self.device)
        hist = torch.maximum(start[:, None], anchor[:, None] + rel)
        result = {
            "obs_hist": data["obs"][hist[:, -hist_len:]],
            "act_hist": data["a_prev"][hist[:, -hist_len:]],
            "state_0": data["state_vec"][anchor],
        }
        if horizon:
            future = anchor[:, None] + torch.arange(horizon, device=self.device)
            result["state_fut"] = data["state_vec"][future + 1]
            result["action_fut"] = data["action"][future]
        else:
            result["pm_obs_hist"] = data["pm_obs"][hist[:, -pm_hist_len:]]
            result["a_prev_0"] = data["a_prev"][anchor]
            result["frame_idx"] = data["frame_idx"][anchor]
            result["clip_id"] = data["clip_id"][anchor]
        return result

    @torch.no_grad()
    def sample_wm_windows(self, batch_size: int, k_steps: int = 8, hist_len: int = 50):
        if k_steps < 1:
            raise ValueError("k_steps must be positive")
        return self._sample(batch_size, hist_len, k_steps)

    @torch.no_grad()
    def sample_imag_starts(self, batch_size: int, hist_len: int = 50, pm_hist_len: int = 10):
        if pm_hist_len < 1:
            raise ValueError("pm_hist_len must be positive")
        return self._sample(batch_size, hist_len, 0, pm_hist_len)

    @torch.no_grad()
    def compute_delta_stats(self, slot_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute deltas only between successive states in the same episode."""
        if not self.episodes:
            raise ValueError("Delta statistics require at least one transition")
        frames = self._pack()["state_vec"]
        valid = torch.ones(len(frames), device=self.device, dtype=torch.bool)
        valid[self._starts] = False
        indices = valid.nonzero().flatten()
        current = WAVState.unpack_vector(frames[indices - 1])
        following = WAVState.unpack_vector(frames[indices])
        deltas = compute_state_delta(current, following, slot_mask)
        return deltas.mean(dim=0), deltas.std(dim=0, unbiased=False).clamp(min=0.02)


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
    replay=None,
) -> Dict[str, float]:
    """Stage 1: Calibrate WAV World-Model on logged target transitions (beta=0, NO aux SysID)."""
    if num_steps <= 0:
        return {"wm_cal_loss": 0.0, "wm_cal_steps": 0}

    def backward(win):
        with _rotations.using(getattr(wav, "_rotations", None)):
            loss, _, _ = _bf16.predict(prediction_loss, wav, win, kappa_r, slot_mask, length_scale, use_bf16)
        loss.backward()
        return loss.detach()

    replay = replay or BackwardReplay()
    params = [p for p in wav.parameters() if p.requires_grad]
    losses = []
    for _ in range(num_steps):
        win = buf.sample_wm_windows(batch_size=batch_size, k_steps=k_steps)
        if win is None:
            break
        opt_wm.zero_grad(set_to_none=True)
        loss = replay(backward, win, params)
        torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)
        opt_wm.step()
        losses.append(loss.item())

    return {
        "wm_cal_loss": sum(losses) / max(len(losses), 1),
        "wm_cal_steps": len(losses),
    }


def _wm_report(metrics):
    return {k: None if v is None else round(v, 5) for k, v in metrics.items()}


def _metric_text(metrics, key="target_nse_32"):
    value = metrics.get(key)
    return "n/a" if value is None else f"{value:.4f}"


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
    replay=None,
) -> Dict[str, Optional[float]]:
    max_h = max(horizons)
    win = buf.sample_wm_windows(batch_size=batch_size, k_steps=max_h, hist_len=50)
    if win is None:
        missing = {f"target_nse_{max_h}": None}
        shorter = tuple(h for h in horizons if h < max_h)
        if not shorter:
            return missing
        # Additional diagnostic draws must not shift the training RNG stream.
        device = torch.device(buf.device)
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            scores = _eval_target_wm_nse(wav, buf, kappa_r, slot_mask, length_scale, shorter, batch_size, use_bf16)
        return scores | missing
    def predict(batch):
        with _rotations.using(getattr(wav, "_rotations", None)):
            return _bf16.predict(open_loop, wav, batch, kappa_r, slot_mask, length_scale, use_bf16)

    predicted = predict(win) if replay is None else replay(predict, win)
    return {f"target_{k}": v for k, v in prediction_metrics(predicted, win, slot_mask, horizons).items()}


def _log_mean(values):
    """Keep the original Python sum of the per-step scalars with one host transfer."""
    return sum(torch.stack(values).tolist()) / len(values) if values else 0.0


def _imagination_policy_and_critic_update(
    wav: WAVTransformer,
    bridge: Optional[PartyMimicExternalBridge],
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    buf: TargetEpisodeBuffer,
    ref_env: BlackBoxTargetEnv,
    fk: DifferentiableFK,
    cfg: AdaptConfig,
    replay=None,
    motion=None,
) -> Dict[str, float]:
    """Stage 2: T=32 differentiable imagination BPTT policy update + TD(lambda=0.95) critic update."""
    rew_cfg = RewardConfig(sigma_pos=cfg.sigma_pos, sigma_rot=cfg.sigma_rot)
    if cfg.policy_type == "external_pm":
        if bridge is None:
            raise ValueError("External adaptation requires a PartyMimic bridge")
        bridge.configure_trainable(train_decoder_only=True)
    else:
        bridge = None

    def backward(starts):
        objective, bc, critic = imagine(wav, ref_env, fk, starts, cfg, rew_cfg, bridge, motion=motion)
        loss = -objective.mean()
        if cfg.alpha_bc > 0:
            loss = loss / objective.abs().mean().detach().clamp(min=1.0) + cfg.alpha_bc * bc
        loss.backward()
        # Features and TD targets are detached. The two backward passes
        # touch disjoint parameters, so both can run before either Adam step.
        if critic is None:
            return objective.detach(), bc.detach(), None
        wav.value_head.requires_grad_(True)
        value_loss = critic_loss(wav, critic)
        value_loss.backward()
        return objective.detach(), bc.detach(), value_loss.detach()

    replay = replay or BackwardReplay()
    params = list(bridge.trainable_parameters() if bridge is not None else wav.action_parameters())
    values = list(wav.value_parameters()) if cfg.mode != "no_value" else []
    captured = params + values
    returns, penalties, losses = [], [], []
    for _ in range(cfg.policy_steps_per_round):
        starts = buf.sample_imag_starts(cfg.imag_batch_size)
        if starts is None:
            break
        wav.set_role_trainable(context=False, world_model=False, action=bridge is None, value=False, aux_sysid=False)
        opt_actor.zero_grad(set_to_none=True)
        if values:
            opt_critic.zero_grad(set_to_none=True)
        objective, bc, loss_v = replay(backward, starts, captured)
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
        opt_actor.step()
        returns.append(objective.detach().mean())
        penalties.append(bc.clone())
        if loss_v is None:
            continue
        wav.set_role_trainable(context=False, world_model=False, action=False, value=True, aux_sysid=False)
        torch.nn.utils.clip_grad_norm_(values, cfg.grad_clip, error_if_nonfinite=True)
        opt_critic.step()
        losses.append(loss_v.clone())

    return {
        "imag_return": _log_mean(returns),
        "bc_loss": _log_mean(penalties),
        "val_loss": _log_mean(losses),
        "policy_steps": len(returns),
    }


def _external_policy(bridge):
    replay = ForwardReplay()

    def predict(batch):
        return bridge.forward_canonical(batch["history"], batch["goal"])[0]

    def act(history, out):
        return replay(predict, {"history": history, "goal": out.pm_goal})

    return act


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
    writer = EpisodeWriter(buf, env, step_budget)
    out = env.reset()
    external = _external_policy(bridge) if policy_type == "external_pm" else None
    history = ActorHistory(out.obs_proprio)
    pm = out.pm_obs[:, None].expand(-1, 10, -1)
    while writer.remaining > 0:
        if external is not None:
            action = external(pm, out)
        else:
            action = history.predict(wav, env.reference, out.frame_idx, out.clip_id, out.wav_state_est, env.morph, use_bf16)
        if expl_noise > 0:
            action = (action + torch.randn_like(action) * expl_noise) * env.morph.slot_mask
        writer.record(out.wav_state_est, action, out.frame_idx, out.clip_id, out.pm_obs)
        out = env.step(action, action_space="canonical")
        ids = writer.finish(out.done, out.wav_state_est, out.frame_idx, out.clip_id, out.pm_obs)
        if len(ids):
            clips = torch.randint(env.num_clips, (len(ids),), device=env.device)
            out = env.reset(clip_indices=clips, env_ids=ids)
        if policy_type == "external_pm":
            pm = torch.cat((pm[:, 1:], out.pm_obs[:, None]), 1)
            if len(ids):
                pm[ids] = out.pm_obs[ids, None]
        else:
            history.update(out.obs_proprio, action, ids)
    return step_budget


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
    *,
    geometry: Optional[AdamGeometry] = None,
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
        geometry=geometry,
    )
    if policy_type == "external_pm":
        with _rotations.using(getattr(wav, "_rotations", None)):
            return evaluate_blackbox(env, suite_label, _external_policy(bridge), "canonical")

    history = None
    previous = None

    def actor(_, out):
        nonlocal history, previous
        if history is None:
            history = ActorHistory(out.obs_proprio)
        else:
            history.update(out.obs_proprio, previous)
        previous = history.predict(wav, env.reference, out.frame_idx, out.clip_id, out.wav_state_est, env.morph, use_bf16)
        return previous

    return evaluate_blackbox(env, suite_label, actor, "canonical")


def _prepare_cuda(cfg):
    device = torch.empty(0, device=cfg.device).device
    if not _bf16.supported(device):
        return
    # Only compile stateless CUDA sources here. Initialize Warp and touch model
    # buffers on the main thread, with the simulator and its stream in place.
    try:
        if cfg.collect_num_envs in (1, 2) and os.getenv("URA_SMALL_STEP", "1") == "1":
            from ura.bench import _descent, _small_step

            _descent.compile_kernels(device)
            _small_step._compile(device)
        if cfg.use_bf16 and cfg.policy_type == "external_pm":
            _bf16.compile_ops(device)
            _rotations.compile_rotation(device)
            if os.getenv("URA_JOIN_HEADS", "1") == "1":
                from ura.model import _heads
                _heads.compile_heads(device)
    except (OSError, RuntimeError):
        # Normal preparation retries with the final layout and handles fallback.
        return


def _load_pretrained(cfg):
    """Overlap CUDA initialization and kernel compilation with CPU-only Adam dependency imports."""
    if (torch.device(cfg.device).type == "cuda" and not torch.cuda.is_initialized()
            and os.getenv("URA_OVERLAP_SETUP", "1") == "1"):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as worker:
            init = worker.submit(_prepare_cuda, cfg)
            from partymimic.adam_v2 import adam_v2_constants  # noqa: F401
            from partymimic.kinematics import Kinematics  # noqa: F401
            init.result()
    return torch.load(cfg.wav_ckpt, map_location=cfg.device, weights_only=False)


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
    if cfg.mode == "scratch_wm":
        wav = WAVTransformer().to(device)
    else:
        if cfg.wav_ckpt is None or not os.path.exists(cfg.wav_ckpt):
            raise FileNotFoundError(
                f"Mode {cfg.mode!r} requires a valid pretrained --wav_ckpt, got {cfg.wav_ckpt!r}"
            )
        ck = _load_pretrained(cfg)
        wav = WAVTransformer.from_checkpoint(ck, device)

    fused = False
    if cfg.use_bf16 and cfg.policy_type == "external_pm":
        wav.prepare_frozen_context()
        fused = _bf16.prepare(wav)

    # 3. Initialize target policy (external PartyMimic 250k tracker OR URA internal actor)
    total_budget = cfg.max_target_steps
    width, rounds = rollout_plan(total_budget, cfg.num_rounds, cfg.collect_num_envs)
    geometry = AdamGeometry(device)
    target_env = BlackBoxTargetEnv(
        clips=adapt_clips,
        profile=cfg.suite,
        num_envs=width,
        device=device,
        estimator_mode=cfg.estimator_mode,
        seed=cfg.seed,
        geometry=geometry,
    )
    morph = target_env.morph
    fk = geometry.fk

    bridge: Optional[PartyMimicExternalBridge] = None
    motion = None
    if cfg.policy_type == "external_pm":
        bridge = PartyMimicExternalBridge(ckpt_path=cfg.pm_ckpt, morph=morph, device=device)
        bridge.configure_trainable(train_decoder_only=True)
        actor_params = bridge.trainable_parameters()
        # The initial policy is a fresh deep copy and both encoders stay frozen.
        if fused and cfg.policy_steps_per_round:
            motion = encode_pm_motion(target_env, bridge, cfg.imag_batch_size)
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
            device=device, estimator_mode=cfg.estimator_mode, use_bf16=cfg.use_bf16, geometry=geometry,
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
    opt_wm = torch.optim.AdamW(wav.calibration_parameters(train_ctx), lr=cfg.lr_wm, weight_decay=cfg.weight_decay)
    opt_actor = torch.optim.AdamW(actor_params, lr=cfg.lr_actor, weight_decay=cfg.weight_decay)
    opt_critic = torch.optim.AdamW(list(wav.value_parameters()), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)

    # 6. Multi-round closed-loop adaptation strictly within max_target_steps
    buf = TargetEpisodeBuffer(device=device)
    round_logs = []
    total_steps_used = 0

    calibration, policy = BackwardReplay(), BackwardReplay()
    diagnostic = ForwardReplay()
    # Adaptation has one fixed model and no DDP communication to initialize.
    calibration.warmup_steps = policy.warmup_steps = 0 if fused else 1
    for rnd, steps_this_round in enumerate(rounds, 1):
        t_r0 = time.perf_counter()
        with _rotations.using(getattr(wav, "_rotations", None)):
            collected = _collect_target_rollouts(
                target_env, buf, cfg.policy_type, bridge, wav,
                step_budget=steps_this_round,
                expl_noise=cfg.collect_expl_noise,
                use_bf16=cfg.use_bf16,
            )
        total_steps_used += collected
        assert total_steps_used == buf.transition_count <= total_budget

        # If scratch_wm, initialize empirical delta stats on Round 1 directly from target buffer
        if cfg.mode == "scratch_wm" and rnd == 1:
            d_mean, d_std = buf.compute_delta_stats(morph.slot_mask)
            wav.delta_mean.copy_(d_mean)
            wav.delta_std.copy_(d_std)

        wm_nse_before = _eval_target_wm_nse(
            wav, buf, morph.kappa, morph.slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=min(64, max(16, cfg.wm_batch_size)), use_bf16=cfg.use_bf16, replay=diagnostic,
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
            use_bf16=cfg.use_bf16, replay=calibration,
        )
        wm_nse_after = _eval_target_wm_nse(
            wav, buf, morph.kappa, morph.slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=min(64, max(16, cfg.wm_batch_size)), use_bf16=cfg.use_bf16, replay=diagnostic,
        )

        # ---- Stage 2: Differentiable Imagination Policy & Critic Update ----
        pol_log = _imagination_policy_and_critic_update(
            wav, bridge, opt_actor, opt_critic, buf, target_env, fk, cfg, replay=policy, motion=motion
        )

        r_time = time.perf_counter() - t_r0
        r_rec = {
            "round": rnd,
            "steps_collected": collected,
            "total_steps_used": total_steps_used,
            "round_wall_s": round(r_time, 2),
            "wm_before": _wm_report(wm_nse_before),
            "wm_after": _wm_report(wm_nse_after),
            "wm_train": {k: round(v, 5) if isinstance(v, float) else v for k, v in wm_log.items()},
            "policy_train": {k: round(v, 5) if isinstance(v, float) else v for k, v in pol_log.items()},
        }
        round_logs.append(r_rec)
        print(
            f"[Round {rnd}/{cfg.num_rounds}] steps={total_steps_used}/{total_budget} ({r_time:.1f}s) | "
            f"WM NSE32: {_metric_text(wm_nse_before)} -> {_metric_text(wm_nse_after)} | "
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
            device=device, estimator_mode=cfg.estimator_mode, use_bf16=cfg.use_bf16, geometry=geometry,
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
