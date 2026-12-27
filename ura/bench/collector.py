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


def collect_blackbox_rollouts(
    env: BlackBoxTargetEnv,
    policy_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    budget_minutes: float = 4.0,
    exploration_std: float = 0.0,
    seed: int = 0,
    save_path: str | None = None,
    random_start: bool = False,
) -> dict[str, torch.Tensor | dict]:
    """Collect up to exactly `budget_minutes * 60 * 50` steps on a BlackBoxTargetEnv."""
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
        ids = torch.tensor([(next_clip + i) % C for i in range(k)], dtype=torch.long, device=dev)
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
    ep_records: dict[int, list[dict[str, torch.Tensor]]] = {i: [] for i in range(N)}

    total_collected = 0
    with torch.no_grad():
        while total_collected < max_steps:
            remaining = max_steps - total_collected
            take_n = min(N, remaining)

            a_mean = policy_fn(obs_hist, out.pm_goal)
            if exploration_std > 0.0:
                noise = torch.randn(a_mean.shape, device=dev, generator=rng) * exploration_std
                a_pm = a_mean + noise
            else:
                a_pm = a_mean
            a_canon = native_action_to_canonical(a_pm, env.morph.action_scale_native, env.morph.native_to_slot)

            cur_state_vec = out.wav_state_est.pack_vector().detach()
            cur_o = out.obs_proprio.detach()
            cur_hist = obs_hist.detach().clone()
            cur_goal = out.pm_goal.detach()
            cur_clip = out.clip_id.detach()
            cur_frame = out.frame_idx.detach()

            next_out = env.step(a_pm, action_space="pm_raw")
            next_state_vec = next_out.wav_state_est.pack_vector().detach()

            for i in range(take_n):
                eid = int(ep_ids[i].item())
                ep_records[eid].append(
                    {
                        "state_est": cur_state_vec[i].cpu(),
                        "next_state_est": next_state_vec[i].cpu(),
                        "o_t": cur_o[i].cpu(),
                        "a_prev": a_prev_canon[i].detach().cpu(),
                        "a_t": a_canon[i].detach().cpu(),
                        "a_pm": a_pm[i].detach().cpu(),
                        "a_pm_mean": a_mean[i].detach().cpu(),
                        "pm_obs_hist": cur_hist[i].cpu(),
                        "pm_goal": cur_goal[i].cpu(),
                        "clip_id": cur_clip[i].to(torch.int32).cpu(),
                        "frame_idx": cur_frame[i].to(torch.int32).cpu(),
                        "done": next_out.done[i].to(torch.bool).cpu(),
                        "fell": next_out.fell[i].to(torch.bool).cpu(),
                    }
                )
            total_collected += take_n

            done_mask = next_out.done
            obs_hist = torch.cat((obs_hist[:, 1:], next_out.pm_obs.unsqueeze(1)), dim=1)
            a_prev_canon = a_canon
            out = next_out

            if bool(done_mask.any()) and total_collected < max_steps:
                done_ids = done_mask.nonzero(as_tuple=False).flatten()
                new_clips = _next_clips(len(done_ids))
                out = env.reset(
                    clip_indices=new_clips,
                    start_offsets=_sample_offsets(new_clips),
                    env_ids=done_ids,
                )
                obs_hist[done_ids] = out.pm_obs[done_ids].unsqueeze(1).repeat(1, Hh, 1)
                a_prev_canon[done_ids] = 0.0
                for idx_i in done_ids.tolist():
                    ep_ids[idx_i] = next_ep_id
                    ep_records[next_ep_id] = []
                    next_ep_id += 1

    keys = (
        "state_est",
        "next_state_est",
        "o_t",
        "a_prev",
        "a_t",
        "a_pm",
        "a_pm_mean",
        "pm_obs_hist",
        "pm_goal",
        "clip_id",
        "frame_idx",
        "done",
        "fell",
    )
    flat: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    ep_id_list: list[int] = []
    for eid in sorted(ep_records.keys()):
        recs = ep_records[eid]
        if not recs:
            continue
        for r in recs:
            for k in keys:
                flat[k].append(r[k])
            ep_id_list.append(eid)

    dataset: dict[str, torch.Tensor | dict] = {k: torch.stack(flat[k], dim=0) for k in keys}
    dataset["episode_id"] = torch.tensor(ep_id_list, dtype=torch.int32)
    T_final = int(dataset["o_t"].shape[0])
    assert T_final == max_steps, f"Collected {T_final} != budget {max_steps}"

    dataset["meta"] = {
        "robot": env.morph.name,
        "profile_name": env.profile_name,
        "budget_minutes": float(budget_minutes),
        "max_steps": int(max_steps),
        "total_steps": int(T_final),
        "control_dt": CONTROL_DT,
        "estimator_mode": env._estimator_mode,
        "exploration_std": float(exploration_std),
        "clip_ids": [sp.clip_id for sp in env.clips],
        "num_episodes": len([eid for eid, r in ep_records.items() if r]),
    }

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(dataset, save_path)
    return dataset


def load_collected_buffer(path: str, map_location: str = "cpu") -> dict[str, torch.Tensor | dict]:
    return torch.load(path, map_location=map_location, weights_only=False)
