"""Strict minute-budget privilege-free black-box rollout collector (50 Hz = 3,000 steps/min).

Records ONLY privilege-free transitions (estimated WAVState, 68-D proprio, canonical/PM actions,
10-step PM obs history, reference goal, clip/frame/done/episode IDs) sorted contiguously per
episode so downstream WAV calibration (k=8 open-loop + 50-step history) and model-free baselines
can slice contiguous trajectories cleanly.
"""

from __future__ import annotations

import os
from typing import Callable

import torch

from ..interfaces import CONTROL_DT, NUM_SLOTS, native_action_to_canonical
from .mismatch_env import BlackBoxStepOutput, BlackBoxTargetEnv


def rollout_plan(total, rounds, max_envs):
    """Choose the largest fitting vector width and distribute complete simulator ticks."""
    if total < rounds or min(rounds, max_envs) < 1:
        raise ValueError("Need at least one transition per round and one environment")
    limit = min(max_envs, total // rounds)
    width = next(n for n in range(limit, 0, -1) if total % n == 0)
    base, extra = divmod(total // width, rounds)
    return width, [(base + (i < extra)) * width for i in range(rounds)]


@torch.no_grad()
def collect_blackbox_rollouts(
    env: BlackBoxTargetEnv,
    policy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    budget_minutes: float = 4.0,
    exploration_std: float = 0.0,
    seed: int = 0,
    save_path: str | None = None,
    random_start: bool = False,
) -> dict[str, torch.Tensor | dict]:
    """Record the requested count. Use rollout_plan before constructing the environment
    when every lane in the last simulator tick must count toward the budget.
    """
    max_steps = int(round(budget_minutes * 60.0 / CONTROL_DT))
    assert max_steps > 0, f"Invalid budget_minutes={budget_minutes}"

    dev = env.device
    N = env.num_envs
    C = env.num_clips
    Hh = 10
    rng = torch.Generator(device=dev)
    rng.manual_seed(seed)

    next_clip = 0

    def _next_clips(k: int) -> torch.Tensor:
        nonlocal next_clip
        ids = (torch.arange(k, device=dev) + next_clip) % C
        next_clip = (next_clip + k) % C
        return ids

    def _sample_offsets(clip_ids: torch.Tensor) -> torch.Tensor | None:
        if not random_start:
            return None
        offs = []
        for cid in clip_ids.tolist():
            clen = env.get_reference_clip_length(cid)
            hi = max(1, clen - 60)
            offs.append(int(torch.randint(0, hi, (1,), device=dev, generator=rng).item()))
        return torch.tensor(offs, dtype=torch.long, device=dev)

    init_clips = _next_clips(N)
    out: BlackBoxStepOutput = env.reset(clip_indices=init_clips, start_offsets=_sample_offsets(init_clips))
    obs_hist = out.pm_obs.unsqueeze(1).repeat(1, Hh, 1)
    a_prev_canon = torch.zeros(N, NUM_SLOTS, device=dev)

    ep_ids = torch.arange(N, dtype=torch.long, device=dev)
    next_ep_id = N
    columns = {}
    for start in range(0, max_steps, N):
        count = min(N, max_steps - start)
        a_mean = policy_fn(obs_hist, out.pm_goal)
        a_pm = a_mean
        if exploration_std > 0:
            a_pm = a_mean + torch.randn(a_mean.shape, device=dev, generator=rng) * exploration_std
        a_canon = native_action_to_canonical(a_pm, env.morph.action_scale_native, env.morph.native_to_slot)
        current = dict(state_est=out.wav_state_est.pack_vector(), o_t=out.obs_proprio, a_prev=a_prev_canon,
                       a_t=a_canon, a_pm=a_pm, a_pm_mean=a_mean, pm_obs_hist=obs_hist, pm_goal=out.pm_goal,
                       clip_id=out.clip_id.int(), frame_idx=out.frame_idx.int(), episode_id=ep_ids.int())
        out = env.step(a_pm, action_space="pm_raw")
        current.update(next_state_est=out.wav_state_est.pack_vector(), done=out.done.bool(), fell=out.fell.bool())
        if not columns:
            columns = {k: v.new_empty((max_steps, *v.shape[1:])) for k, v in current.items()}
        for key, values in current.items():
            columns[key][start:start + count].copy_(values[:count])

        obs_hist = torch.cat((obs_hist[:, 1:], out.pm_obs[:, None]), 1)
        a_prev_canon = a_canon
        done_ids = out.done.nonzero().flatten()
        if not len(done_ids) or start + count == max_steps:
            continue
        clips = _next_clips(len(done_ids))
        out = env.reset(clip_indices=clips, start_offsets=_sample_offsets(clips), env_ids=done_ids)
        obs_hist[done_ids] = out.pm_obs[done_ids, None]
        a_prev_canon[done_ids] = 0
        ep_ids[done_ids] = torch.arange(len(done_ids), device=dev) + next_ep_id
        next_ep_id += len(done_ids)

    # Stable order preserves time within each lane. Copy each column once.
    order = torch.argsort(columns["episode_id"], stable=True)
    dataset = {key: col.index_select(0, order).cpu() for key, col in columns.items()}
    dataset["meta"] = {
        "robot": env.morph.name,
        "profile_name": env.profile_name,
        "budget_minutes": float(budget_minutes),
        "max_steps": int(max_steps),
        "total_steps": max_steps,
        "executed_lane_steps": ((max_steps + N - 1) // N) * N,
        "control_dt": CONTROL_DT,
        "estimator_mode": env._estimator_mode,
        "exploration_std": float(exploration_std),
        "clip_ids": [sp.clip_id for sp in env.clips],
        "num_episodes": len(dataset["episode_id"].unique_consecutive()),
    }

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(dataset, save_path)
    return dataset


def load_collected_buffer(path: str, map_location: str = "cpu") -> dict[str, torch.Tensor | dict]:
    return torch.load(path, map_location=map_location, weights_only=False)
