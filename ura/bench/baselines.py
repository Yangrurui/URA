"""Baseline 1 (Zero-Shot 250k Adam V2) and Baseline 2 (4-Minute Privilege-Free Model-Free PPO).

Both baselines strictly operate on BlackBoxTargetEnv without accessing any hidden physics parameters.
Model-Free PPO updates ONLY the exact same decoder parameters (`policy.dec`) as URA external adaptation,
keeping `enc`, `obs_norm`, and `goal_norm` strictly frozen under the exact 12,000-step (4 min @ 50 Hz) budget.
"""

from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn

from ..fk import DifferentiableFK
from ..interfaces import (
    CONTROL_DT,
    WAVState,
    mv3,
    rot_geodesic_angle,
    yaw_mat,
)
from ..morphology import RobotMorphology
from .clips import ClipSpec, get_suite_clips
from .collector import collect_blackbox_rollouts
from .metrics import EpisodeMetrics, SuiteMetrics, aggregate_suite_metrics, compute_episode_metrics
from .mismatch_env import BlackBoxTargetEnv


@torch.no_grad()
def evaluate_policy_on_clips(
    policy: nn.Module,
    clips: Sequence[ClipSpec],
    suite_name: str,
    profile_name: str = "nominal",
    device: str = "cuda:0",
    estimator_mode: str = "clean",
    seed: int = 0,
) -> SuiteMetrics:
    """Deterministic zero-shot / post-adaptation evaluation of a PartyMimic Policy on a clip suite."""
    policy.eval()
    env = BlackBoxTargetEnv(
        clips=clips,
        profile=profile_name,
        num_envs=len(clips),
        device=device,
        estimator_mode=estimator_mode,
        end_hold_frames=0,
        seed=seed,
    )
    N = len(clips)
    Hh = 10
    clip_ids = torch.arange(N, dtype=torch.long, device=device)
    out = env.reset(clip_indices=clip_ids)
    obs_hist = out.pm_obs.unsqueeze(1).repeat(1, Hh, 1)

    max_len = max(env.get_reference_clip_length(i) for i in range(N))
    r_bp_list, ref_bp_list = [], []
    r_qroot_list, ref_qroot_list = [], []
    r_q_list, ref_q_list = [], []
    alive_list = []

    done_prev = torch.zeros(N, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        alive_now = ~done_prev
        r_bp, ref_bp, r_qr, ref_qr, r_q, ref_q = env.eval_mocap_pose()
        r_bp_list.append(r_bp.cpu())
        ref_bp_list.append(ref_bp.cpu())
        r_qroot_list.append(r_qr.cpu())
        ref_qroot_list.append(ref_qr.cpu())
        r_q_list.append(r_q.cpu())
        ref_q_list.append(ref_q.cpu())
        alive_list.append(alive_now.cpu())

        a_pm = policy(obs_hist, out.pm_goal)
        out = env.step(a_pm, action_space="pm_raw")
        obs_hist = torch.cat((obs_hist[:, 1:], out.pm_obs.unsqueeze(1)), dim=1)
        done_prev = out.done
        if bool(done_prev.all()):
            break

    r_bp_all = torch.stack(r_bp_list, dim=0)
    ref_bp_all = torch.stack(ref_bp_list, dim=0)
    r_qr_all = torch.stack(r_qroot_list, dim=0)
    ref_qr_all = torch.stack(ref_qroot_list, dim=0)
    r_q_all = torch.stack(r_q_list, dim=0)
    ref_q_all = torch.stack(ref_q_list, dim=0)
    alive_all = torch.stack(alive_list, dim=0)
    fell_final = out.fell.cpu()
    slot_mask = env.morph.slot_mask.cpu()
    length_scale = env.morph.length_scale

    episodes: list[EpisodeMetrics] = []
    for i, sp in enumerate(clips):
        full_steps = env.get_reference_clip_length(i) - 1
        clip_steps = min(full_steps, r_bp_all.shape[0])
        ep = compute_episode_metrics(
            clip_id=sp.clip_id,
            suite=suite_name,
            robot_body_pos=r_bp_all[:clip_steps, i],
            ref_body_pos=ref_bp_all[:clip_steps, i],
            robot_root_quat=r_qr_all[:clip_steps, i],
            ref_root_quat=ref_qr_all[:clip_steps, i],
            robot_q=r_q_all[:clip_steps, i],
            ref_q=ref_q_all[:clip_steps, i],
            alive_mask=alive_all[:clip_steps, i],
            fell=bool(fell_final[i].item()),
            length_scale=length_scale,
            slot_mask=slot_mask,
            clip_total_steps=full_steps,
        )
        episodes.append(ep)

    del env
    torch.cuda.empty_cache()
    return aggregate_suite_metrics(suite_name, episodes)


def evaluate_policy_all_suites(
    policy: nn.Module,
    profile_name: str,
    suites: Sequence[str] = ("hard_dance", "agile", "held_out"),
    device: str = "cuda:0",
    estimator_mode: str = "clean",
    seed: int = 0,
) -> dict[str, SuiteMetrics]:
    results: dict[str, SuiteMetrics] = {}
    for sname in suites:
        clips = get_suite_clips(sname)
        results[sname] = evaluate_policy_on_clips(
            policy=policy,
            clips=clips,
            suite_name=sname,
            profile_name=profile_name,
            device=device,
            estimator_mode=estimator_mode,
            seed=seed,
        )
    return results


@torch.no_grad()
def compute_privilege_free_reward(
    wav_state_est: WAVState,
    ref_frame: dict[str, torch.Tensor],
    a_canon: torch.Tensor,
    a_prev_canon: torch.Tensor,
    fk: DifferentiableFK,
    morph: RobotMorphology,
) -> torch.Tensor:
    """Privilege-free analytic tracking reward (SPEC.md §3.4) from estimated WAVState + pure reference."""
    r = morph.length_scale
    bp, bq, bR, bv, bw = fk.forward_state_with_vel(wav_state_est)

    # Heading-aligned comparison so estimator xy drift does not corrupt local tracking reward
    R_r = wav_state_est.rot_mat()
    H_r = yaw_mat(R_r)
    H_ref = yaw_mat(ref_frame["root_R"])

    r_xy0 = torch.cat((wav_state_est.root_pos[..., :2], torch.zeros_like(wav_state_est.root_pos[..., 2:3])), dim=-1)
    ref_xy0 = torch.cat((ref_frame["root_pos"][..., :2], torch.zeros_like(ref_frame["root_pos"][..., 2:3])), dim=-1)
    dH = torch.matmul(H_r, H_ref.transpose(-1, -2))
    ref_bp_h = r_xy0.unsqueeze(-2) + mv3(dH.unsqueeze(-3), ref_frame["body_pos_w"] - ref_xy0.unsqueeze(-2))
    ref_bR_h = torch.matmul(dH.unsqueeze(-3), ref_frame["body_rot_w"])
    ref_bv_h = mv3(dH.unsqueeze(-3), ref_frame["body_lin_vel_w"])
    ref_bw_h = mv3(dH.unsqueeze(-3), ref_frame["body_ang_vel_w"])

    e_z = ((bp[..., :, 2] - ref_bp_h[..., :, 2]) ** 2).mean(dim=-1)
    e_pos = ((bp - ref_bp_h) ** 2).sum(dim=-1).mean(dim=-1)
    e_rot = (rot_geodesic_angle(bR, ref_bR_h) ** 2).mean(dim=-1)
    e_lv = ((bv - ref_bv_h) ** 2).sum(dim=-1).mean(dim=-1)
    e_av = ((bw - ref_bw_h) ** 2).sum(dim=-1).mean(dim=-1)

    r_height = 0.5 * torch.exp(-e_z / ((0.3 * r) ** 2))
    r_pos = 1.0 * torch.exp(-e_pos / ((0.3 * r) ** 2))
    r_rot = 1.0 * torch.exp(-e_rot / (0.4 ** 2))
    r_lv = 1.0 * torch.exp(-e_lv / ((1.0 * r) ** 2))
    r_av = 1.0 * torch.exp(-e_av / (3.14 ** 2))
    r_surv = 1.0

    r_act_rate = -0.1 * ((a_canon - a_prev_canon) ** 2).sum(dim=-1)
    q = wav_state_est.q
    viol_hi = torch.relu(q - morph.q_hi_slot)
    viol_lo = torch.relu(morph.q_lo_slot - q)
    r_jlim = -10.0 * ((viol_hi + viol_lo) * morph.slot_mask).sum(dim=-1)

    return (r_height + r_pos + r_rot + r_lv + r_av + r_surv + r_act_rate + r_jlim) * CONTROL_DT


class _PrivilegeFreeValueNet(nn.Module):
    """Lightweight privilege-free Value baseline reading ONLY (pm_obs_hist, pm_goal)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_model_free_4min_ppo(
    base_policy: nn.Module,
    train_clips: Sequence[ClipSpec],
    profile_name: str,
    budget_minutes: float = 4.0,
    num_rounds: int = 4,
    device: str = "cuda:0",
    estimator_mode: str = "low",
    exploration_std: float = 0.08,
    actor_lr: float = 2.4e-5,
    critic_lr: float = 3e-4,
    ppo_epochs: int = 6,
    minibatch_size: int = 256,
    clip_eps: float = 0.2,
    bc_weight: float = 0.2,
    gamma: float = 0.99,
    lam: float = 0.95,
    seed: int = 0,
    save_buffer_dir: str | None = None,
) -> tuple[nn.Module, list[dict], int]:
    """Model-Free PPO fine-tuning baseline under strict 4-min (12,000-step) black-box budget."""
    torch.manual_seed(seed)
    policy = copy.deepcopy(base_policy).to(device)
    ref_policy = copy.deepcopy(base_policy).to(device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    # Freeze everything except policy.dec (strictly matches URA external policy adapter)
    for p in policy.parameters():
        p.requires_grad_(False)
    for p in policy.dec.parameters():
        p.requires_grad_(True)
    policy.obs_norm.eval()
    policy.goal_norm.eval()

    act_dim = 25
    log_std = nn.Parameter(torch.full((act_dim,), math.log(exploration_std), device=device))
    val_net = _PrivilegeFreeValueNet(10 * 87 + 65).to(device)

    opt_pi = torch.optim.AdamW(list(policy.dec.parameters()) + [log_std], lr=actor_lr, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(val_net.parameters(), lr=critic_lr, weight_decay=1e-4)

    env = BlackBoxTargetEnv(
        clips=train_clips,
        profile=profile_name,
        num_envs=len(train_clips),
        device=device,
        estimator_mode=estimator_mode,
        end_hold_frames=0,
        seed=seed,
    )

    round_minutes = budget_minutes / num_rounds
    total_steps_used = 0
    history: list[dict] = []

    for r_idx in range(num_rounds):
        policy.eval()
        cur_std = float(log_std.detach().exp().clamp(0.02, 0.25).mean().item())
        buf_path = (
            f"{save_buffer_dir}/mf_ppo_{profile_name}_r{r_idx}.pt" if save_buffer_dir is not None else None
        )
        buf = collect_blackbox_rollouts(
            env=env,
            policy_fn=lambda h, g: policy(h, g),
            budget_minutes=round_minutes,
            exploration_std=cur_std,
            seed=seed + 100 * r_idx,
            save_path=buf_path,
            random_start=(r_idx > 0),
        )
        T = int(buf["o_t"].shape[0])
        total_steps_used += T

        obs_hist = buf["pm_obs_hist"].to(device)
        goal = buf["pm_goal"].to(device)
        a_pm = buf["a_pm"].to(device)
        a_canon = buf["a_t"].to(device)
        a_prev_canon = buf["a_prev"].to(device)
        next_s_vec = buf["next_state_est"].to(device)
        frame_idx = buf["frame_idx"].to(device).long()
        done = buf["done"].to(device).float()
        fell = buf["fell"].to(device).float()
        ep_id = buf["episode_id"].to(device)

        with torch.no_grad():
            next_wav = WAVState.unpack_vector(next_s_vec)
            ref_next = env.get_reference_frames(frame_idx + 1)
            rew = compute_privilege_free_reward(next_wav, ref_next, a_canon, a_prev_canon, env.fk, env.morph)
            rew = rew - 0.5 * fell

            v_in = torch.cat((policy.obs_norm(obs_hist).flatten(-2), policy.goal_norm(goal)), dim=-1)
            vals = val_net(v_in)

            adv = torch.zeros(T, device=device)
            ret = torch.zeros(T, device=device)
            gae = 0.0
            for t in range(T - 1, -1, -1):
                same_ep = (t < T - 1) and (ep_id[t + 1] == ep_id[t]) and (done[t] < 0.5)
                v_next = vals[t + 1] if same_ep else 0.0
                delta = rew[t] + gamma * v_next - vals[t]
                gae = delta + (gamma * lam * gae if same_ep else 0.0)
                adv[t] = gae
                ret[t] = gae + vals[t]

            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-6)
            old_mu = policy(obs_hist, goal)
            ref_mu = ref_policy(obs_hist, goal)
            old_std = log_std.exp().clamp(0.02, 0.25)
            old_logp = (-0.5 * (((a_pm - old_mu) / old_std) ** 2 + 2.0 * old_std.log() + math.log(2.0 * math.pi))).sum(-1)

        policy.dec.train()
        val_net.train()
        pi_losses, v_losses, bc_losses = [], [], []
        for _ in range(ppo_epochs):
            perm = torch.randperm(T, device=device)
            for start in range(0, T, minibatch_size):
                idx = perm[start : start + minibatch_size]
                mu = policy(obs_hist[idx], goal[idx])
                std = log_std.exp().clamp(0.02, 0.25)
                logp = (-0.5 * (((a_pm[idx] - mu) / std) ** 2 + 2.0 * std.log() + math.log(2.0 * math.pi))).sum(-1)
                ratio = torch.exp((logp - old_logp[idx]).clamp(-5.0, 5.0))
                surr1 = ratio * adv_norm[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm[idx]
                ppo_loss = -torch.min(surr1, surr2).mean()
                bc_loss = ((mu - ref_mu[idx]) ** 2).mean()
                loss_pi = ppo_loss + bc_weight * bc_loss

                opt_pi.zero_grad()
                loss_pi.backward()
                nn.utils.clip_grad_norm_(list(policy.dec.parameters()) + [log_std], 1.0)
                opt_pi.step()

                v_pred = val_net(v_in[idx])
                loss_v = ((v_pred - ret[idx]) ** 2).mean()
                opt_v.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(val_net.parameters(), 1.0)
                opt_v.step()

                pi_losses.append(float(ppo_loss.item()))
                v_losses.append(float(loss_v.item()))
                bc_losses.append(float(bc_loss.item()))

        history.append(
            {
                "round": r_idx + 1,
                "steps_round": T,
                "steps_cum": total_steps_used,
                "mean_rew": float(rew.mean().item()),
                "fall_events": int(fell.sum().item()),
                "ppo_loss": float(sum(pi_losses) / max(len(pi_losses), 1)),
                "v_loss": float(sum(v_losses) / max(len(v_losses), 1)),
                "bc_loss": float(sum(bc_losses) / max(len(bc_losses), 1)),
                "action_std": float(log_std.detach().exp().clamp(0.02, 0.25).mean().item()),
            }
        )

    assert total_steps_used <= int(round(budget_minutes * 60.0 / CONTROL_DT)), (
        f"Exceeded budget: {total_steps_used}"
    )
    policy.eval()
    del env
    torch.cuda.empty_cache()
    return policy, history, total_steps_used
