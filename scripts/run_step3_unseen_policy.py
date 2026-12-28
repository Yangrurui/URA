#!/usr/bin/env python3
"""Step 3: Strictly Unseen Commercial Humanoid (Fourier N1, 23-DoF, 39.7 kg) End-to-End URA Policy Adaptation.

Directly benchmarks URA internal Action Role (4.64M) + Context (4.63M) + WM (4.23M) + Value (0.91M)
on strictly unseen commercial humanoid Fourier N1 across 5 held-out LAFAN34 walk/jog/turn clips
(indices 16, 18, 22, 25, 33 — strictly disjoint from both 20 Adam V2 eval clips and zoo_max_clips=16).

Strictly privilege-free:
- Zero access to hidden physics / xi_hidden; aux_sysid_head never called (beta=0)
- Strict step budgets: evaluates at 0 min (Zero-Shot), 4.0 min (12,000 steps), and 10.0 min (30,000 steps)
- SPEC §5.1 unseen morphology mode: unfreezes Context + WM (8.86M) in Stage 1; supports --frozen_context ablation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import warp as wp
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
except ImportError:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.paths import ensure_partymimic_on_path

ensure_partymimic_on_path()

from ura.adapt.collection import ActorHistory, collect_zoo
from ura.adapt.ura_adapt import (
    AdaptConfig, TargetEpisodeBuffer, _imagination_policy_and_critic_update,
    _calibrate_wm_on_target, _eval_target_wm_nse, _metric_text, _wm_report,
)
from ura.bench.collector import rollout_plan
from ura.bench.evaluation import Evaluation
from ura.graph import BackwardReplay
from ura.bench.metrics import SuiteMetrics
from ura.interfaces import NUM_SLOTS
from ura.model import WAVTransformer
from ura.reference import initial_frames
from ura.train.pretrain_envs import ZooRobotPretrainEnv
from ura.zoo.retarget import G1_LAFAN34_NPZ

# 5 strictly held-out LAFAN34 walk/jog clips (NOT in zoo_max_clips=16, NOT in 20 Adam V2 eval clips)
UNSEEN_CLIP_SPECS: List[Tuple[int, str, int, int]] = [
    (16, "n1_run1_s2_10s", 500, 1000),
    (18, "n1_run2_s1_10s", 500, 1000),
    (22, "n1_walk1_s1_10s", 500, 1000),
    (25, "n1_walk2_s1_10s", 500, 1000),
    (33, "n1_walk4_s1_10s", 500, 1000),
]


class UnseenTargetEnv(ZooRobotPretrainEnv):
    """Five held-out motions with fixed dynamics. Legacy runs randomize each lane once."""

    def __init__(self, robot_id: str, num_envs: int, device: str = "cuda:0", seed: int = 42, *, nominal=False, packed=False):
        # The parent already calls reset_all. Disable randomization before that
        # call for a genuinely nominal target, including the first simulation tick.
        self._fixed_target = nominal
        windows = [(i, lo, hi) for i, _, lo, hi in UNSEEN_CLIP_SPECS]
        super().__init__(
            robot_id=robot_id,
            num_envs=num_envs,
            device=device,
            max_lafan_clips=None,
            clip_slices=windows if packed else None,
            randomize_nominal_spec=False,
            log_normal_noise_std=0.0,
            seed=seed,
        )
        self.clip_names = [name for _, name, _, _ in UNSEEN_CLIP_SPECS]
        if not packed:
            # Direct callers may rely on absolute LAFAN frame IDs.
            with np.load(G1_LAFAN34_NPZ, allow_pickle=True) as raw:
                offsets, stops = raw["clip_starts"], raw["clip_ends"]
            self._set_clips([int(offsets[i]) + lo for i, lo, _ in windows],
                            [min(int(offsets[i]) + hi, int(stops[i])) - 1 for i, _, hi in windows])
        self._fixed_target = True
        self.reset_all()

    def _randomize_hidden_xi(self, env_ids: torch.Tensor) -> None:
        if self._fixed_target:
            self._joint_offset_native[env_ids] = 0.0
            self.xi_hidden[env_ids] = 0.0
            return
        super()._randomize_hidden_xi(env_ids)

    def reset_to_clips(
        self,
        env_ids: torch.Tensor,
        clip_indices: torch.Tensor,
        start_offsets: Optional[torch.Tensor] = None,
    ) -> None:
        if env_ids.numel() == 0:
            return
        self._randomize_hidden_xi(env_ids)
        c_start = self.clip_start[clip_indices]
        c_end = self.clip_end[clip_indices]
        self._reset_frames(env_ids, initial_frames(c_start, c_end, start_offsets))


@torch.no_grad()
def evaluate_ura_actor_on_unseen(
    wav: WAVTransformer,
    env: UnseenTargetEnv,
    suite_label: str = "fourier_n1_unseen5",
    use_bf16: bool = True,
) -> SuiteMetrics:
    trace = trace_unseen(wav, env, use_bf16)
    return trace.score(suite_label, env.fk, env.morph, env.reference, env.ref_root_quat)


@torch.no_grad()
def trace_unseen(wav, env, use_bf16):
    wav.eval()
    n = env.num_clips
    if env.num_envs < n:
        raise ValueError("Need one evaluation lane per clip")
    ids = torch.arange(n, device=env.device)
    env.reset_to_clips(ids, ids, start_offsets=None)
    trace = Evaluation(env.clip_names, env.clip_len.tolist(), env.device)
    state = env.get_wav_state()[:n]
    history = ActorHistory(state.proprio_obs())
    ref = env.reference
    actions = state.q.new_zeros(env.num_envs, NUM_SLOTS)
    for _ in range(trace.max_steps):
        frame = env.f[:n].clone()
        pose = state.root_pos.clone(), state.root_quat.clone(), state.q, frame
        actions[:n] = history.predict(wav, ref, frame, ids, state, env.morph, use_bf16) * env.morph.slot_mask
        out = env.step_canonical(actions)
        if trace.record(pose, out["term"][:n]):
            break
        state = out["state"][:n]
        history.update(state.proprio_obs(), actions[:n])
    return trace


@torch.no_grad()
def collect_unseen_rollouts(
    env: UnseenTargetEnv,
    buf: TargetEpisodeBuffer,
    wav: WAVTransformer,
    step_budget: int,
    expl_noise: float = 0.03,
    pd_mix_frac: float = 0.0,
    use_bf16: bool = True,
) -> int:
    """Collect <= step_budget privilege-free transitions on the unseen commercial robot."""
    return collect_zoo(env, buf, step_budget, expl_noise, wav, pd_mix_frac, use_bf16)


def imagination_update_ura_actor(
    wav: WAVTransformer,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    buf: TargetEpisodeBuffer,
    env: UnseenTargetEnv,
    num_steps: int = 35,
    batch_size: int = 32,
    imag_horizon: int = 32,
    imag_action_noise: float = 0.05,
    grad_clip: float = 1.0,
    use_bf16: bool = True,
    replay=None,
) -> Dict[str, float]:
    """Stage 2: Update URA internal Action Role (4.64M) & Value Head (0.91M) via T=32 BPTT."""
    cfg = AdaptConfig(
        policy_type="ura_actor", alpha_bc=0.0, policy_steps_per_round=num_steps, imag_batch_size=batch_size,
        imag_horizon=imag_horizon, imag_action_noise=imag_action_noise, grad_clip=grad_clip, use_bf16=use_bf16,
        device=env.device,
    )
    result = _imagination_policy_and_critic_update(wav, None, opt_actor, opt_critic, buf, env, env.fk, cfg, replay)
    result.pop("bc_loss")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--robot_id", default="fourier_n1")
    p.add_argument("--wav_ckpt", required=True)
    p.add_argument("--label", default="wav_cross_66_6000")
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--nominal_target", action="store_true", help="Skip even the initial per-lane dynamics draw")
    p.add_argument("--frozen_context", action="store_true", help="Ablation: freeze Context Role on unseen robot")
    p.add_argument("--budget_min", type=float, default=10.0, help="Total budget in minutes (4.0 or 10.0)")
    p.add_argument("--num_rounds", type=int, default=10)
    p.add_argument("--wm_steps_per_round", type=int, default=30)
    p.add_argument("--policy_steps_per_round", type=int, default=40)
    p.add_argument("--lr_wm", type=float, default=4.8e-5)
    p.add_argument("--lr_actor", type=float, default=4.8e-5)
    p.add_argument("--lr_critic", type=float, default=4.8e-5)
    p.add_argument("--expl_noise", type=float, default=0.03)
    p.add_argument("--pd_mix_round1", type=float, default=0.2, help="Optional privilege-free PD ref exploration fraction on Round 1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda:0"
    t0 = time.perf_counter()

    ck = torch.load(args.wav_ckpt, map_location=device, weights_only=False)
    wav = WAVTransformer.from_checkpoint(ck, device)

    target = dict(robot_id=args.robot_id, device=device, seed=args.seed, nominal=args.nominal_target, packed=True)
    env = UnseenTargetEnv(num_envs=10, **target)
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)

    zs = evaluate_ura_actor_on_unseen(wav, env, suite_label=f"{args.robot_id}_unseen5")
    print(
        "[ZERO-SHOT | %s | %s] Succ=%.1f%% Fall=%.1f%% Comp=%.1f%% MPJPE=%.2fcm G-MPJPE=%.2fcm JMAE=%.4f"
        % (args.robot_id, args.label, zs.success_rate_pct, zs.fall_rate_pct, zs.completion_pct, zs.mpjpe_cm, zs.g_mpjpe_cm, zs.joint_mae_rad),
        flush=True,
    )
    if args.eval_only:
        rep = {
            "label": args.label,
            "wav_ckpt": args.wav_ckpt,
            "robot_id": args.robot_id,
            "nominal_target": args.nominal_target,
            "zero_shot": zs.summary_dict(),
            "zero_shot_per_clip": [e.to_dict() for e in zs.per_clip],
        }
        with open(os.path.join(args.save_dir, f"zeroshot_{args.label}.json"), "w") as f:
            json.dump(rep, f, indent=2)
        env.close()
        return

    train_ctx = not args.frozen_context
    opt_wm = torch.optim.AdamW(wav.calibration_parameters(train_ctx), lr=args.lr_wm, weight_decay=1e-4)
    opt_actor = torch.optim.AdamW(list(wav.action_parameters()), lr=args.lr_actor, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(list(wav.value_parameters()), lr=args.lr_critic, weight_decay=1e-4)

    buf = TargetEpisodeBuffer(device=device)
    total_budget = int(round(args.budget_min * 60.0 * 50.0))
    width, rounds = rollout_plan(total_budget, args.num_rounds, env.num_envs)
    eval_env = env
    if width != env.num_envs:
        env = UnseenTargetEnv(num_envs=width, **target)
    total_steps = 0
    round_logs = []
    milestone_evals: Dict[str, dict] = {}

    calibration, policy = BackwardReplay(), BackwardReplay()
    for rnd, step_b in enumerate(rounds, 1):
        tr0 = time.perf_counter()
        pd_mix = args.pd_mix_round1 if rnd == 1 else 0.0
        col = collect_unseen_rollouts(env, buf, wav, step_budget=step_b, expl_noise=args.expl_noise, pd_mix_frac=pd_mix)
        total_steps += col
        assert total_steps == buf.transition_count <= total_budget

        wm_pre = _eval_target_wm_nse(wav, buf, morph.kappa, slot_mask, morph.length_scale, horizons=(8, 32), batch_size=64)
        wav.set_role_trainable(context=train_ctx, world_model=True, action=False, value=False, aux_sysid=False)
        wm_tr = _calibrate_wm_on_target(
            wav, opt_wm, buf, morph.kappa, slot_mask, morph.length_scale,
            num_steps=args.wm_steps_per_round, batch_size=64, k_steps=8, grad_clip=1.0, use_bf16=True, replay=calibration,
        )
        wm_post = _eval_target_wm_nse(wav, buf, morph.kappa, slot_mask, morph.length_scale, horizons=(8, 32), batch_size=64)

        pol_tr = imagination_update_ura_actor(
            wav, opt_actor, opt_critic, buf, env,
            num_steps=args.policy_steps_per_round, batch_size=32, imag_horizon=32, imag_action_noise=0.05, replay=policy,
        )

        rec = {
            "round": rnd,
            "steps_collected": col,
            "total_steps": total_steps,
            "wall_s": round(time.perf_counter() - tr0, 2),
            "wm_pre": _wm_report(wm_pre),
            "wm_post": _wm_report(wm_post),
            "wm_train": wm_tr,
            "policy_train": pol_tr,
        }
        if total_steps == 12000 or rnd == args.num_rounds:
            ev = evaluate_ura_actor_on_unseen(wav, eval_env, suite_label=f"{args.robot_id}_unseen5")
            tag = "4min_12k" if total_steps == 12000 else f"{args.budget_min:.0f}min_{total_steps}"
            milestone_evals[tag] = {"summary": ev.summary_dict(), "per_clip": [e.to_dict() for e in ev.per_clip]}
            rec["eval_tag"] = tag
            rec["eval"] = ev.summary_dict()
            print(
                "[EVAL %s | %s | rnd %d/%d st=%d] Succ=%.1f%% Fall=%.1f%% Comp=%.1f%% MPJPE=%.2fcm G-MPJPE=%.2fcm JMAE=%.4f | WM32 %s->%s"
                % (tag, args.label, rnd, args.num_rounds, total_steps, ev.success_rate_pct, ev.fall_rate_pct, ev.completion_pct, ev.mpjpe_cm, ev.g_mpjpe_cm, ev.joint_mae_rad, _metric_text(wm_pre), _metric_text(wm_post)),
                flush=True,
            )
        else:
            print(
                "[Rnd %d/%d | %s] st=%d/%d (%.1fs) WM32 %s->%s imag_J=%.2f"
                % (rnd, args.num_rounds, args.label, total_steps, total_budget, rec["wall_s"], _metric_text(wm_pre), _metric_text(wm_post), pol_tr["imag_return"]),
                flush=True,
            )
        round_logs.append(rec)

    report = {
        "args": vars(args),
        "robot_id": args.robot_id,
        "num_dof": env.entry.num_dof,
        "mass_kg": env.entry.mass,
        "clips": env.clip_names,
        "total_steps_used": total_steps,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "zero_shot": zs.summary_dict(),
        "zero_shot_per_clip": [e.to_dict() for e in zs.per_clip],
        "milestones": milestone_evals,
        "rounds": round_logs,
    }
    with open(os.path.join(args.save_dir, "step3_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    torch.save({"wav_cfg": vars(wav.cfg), "state_dict": wav.state_dict(), "args": vars(args)}, os.path.join(args.save_dir, "adapted_wav.pt"))
    env.close()
    if eval_env is not env:
        eval_env.close()


if __name__ == "__main__":
    main()
