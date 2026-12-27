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
import torch.nn.functional as F
import warp as wp

wp.config.log_level = wp.LOG_WARNING
sys.path.insert(0, "/root/URA-repro")
sys.path.insert(0, "/root/PartyMimic/src")

from ura.adapt.ura_adapt import TargetEpisodeBuffer, _calibrate_wm_on_target, _eval_target_wm_nse
from ura.bench.metrics import EpisodeMetrics, SuiteMetrics, aggregate_suite_metrics, compute_episode_metrics
from ura.interfaces import (
    NUM_SLOTS,
    WAVState,
    build_history_tokens,
    integrate_state,
    sample_ref_offsets,
)
from ura.model import (
    RewardConfig,
    WAVConfig,
    WAVTransformer,
    compute_imagined_return,
    compute_td_lambda_targets,
    compute_tracking_reward_and_done,
)
from ura.train.pretrain_envs import ZooRobotPretrainEnv, build_ref_window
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
    """Nominal unseen commercial humanoid env sliced strictly to the 5 held-out 10s locomotion clips."""

    def __init__(self, robot_id: str, num_envs: int, device: str = "cuda:0", seed: int = 42):
        super().__init__(
            robot_id=robot_id,
            num_envs=num_envs,
            device=device,
            max_lafan_clips=None,  # load all 34 LAFAN clips then slice to UNSEEN_CLIP_SPECS
            randomize_nominal_spec=False,
            log_normal_noise_std=0.0,
            seed=seed,
        )
        raw_d = np.load(G1_LAFAN34_NPZ, allow_pickle=True)
        raw_cs = raw_d["clip_starts"].astype(np.int64)
        raw_ce = raw_d["clip_ends"].astype(np.int64) - 1

        starts, ends, names = [], [], []
        for raw_idx, cname, off_s, off_e in UNSEEN_CLIP_SPECS:
            s = int(raw_cs[raw_idx]) + off_s
            e = min(int(raw_cs[raw_idx]) + off_e - 1, int(raw_ce[raw_idx]))
            starts.append(s)
            ends.append(e)
            names.append(cname)

        self.clip_names = names
        self.clip_start = torch.tensor(starts, dtype=torch.long, device=device)
        self.clip_end = torch.tensor(ends, dtype=torch.long, device=device)
        self.clip_len = self.clip_end - self.clip_start + 1
        self.num_clips = len(starts)

        self.clip_id_of_frame.fill_(0)
        for ci in range(self.num_clips):
            self.clip_id_of_frame[self.clip_start[ci] : self.clip_end[ci] + 1] = ci

        self._fixed_target = True
        self.reset_all()

    def _randomize_hidden_xi(self, env_ids: torch.Tensor) -> None:
        if getattr(self, "_fixed_target", False):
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
        if start_offsets is not None:
            frames = torch.minimum(c_start + start_offsets, c_end - 2)
        else:
            frames = c_start.clone()
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev_slot[env_ids] = 0.0

        self.sim.reset(env_ids)
        root_pose = torch.cat((self.ref_root_p[frames], self.ref_root_quat[frames]), dim=-1)
        root_vel = torch.cat((self.ref_root_v_w[frames], self.ref_root_w_w[frames]), dim=-1)
        self.robot.write_root_state_to_sim(torch.cat((root_pose, root_vel), dim=-1), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(
            self.ref_q_native[frames], self.ref_qd_native[frames], env_ids=env_ids
        )
        self.sim.forward()
        self.scene.update(0.0)


@torch.no_grad()
def evaluate_ura_actor_on_unseen(
    wav: WAVTransformer,
    env: UnseenTargetEnv,
    suite_label: str = "fourier_n1_unseen5",
    use_bf16: bool = True,
) -> SuiteMetrics:
    wav.eval()
    device = env.device
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)
    N = env.num_clips
    assert env.num_envs >= N

    env_ids = torch.arange(N, device=device)
    clip_ids = torch.arange(N, device=device)
    env.reset_to_clips(env_ids, clip_ids, start_offsets=None)

    clip_lens = [int(env.clip_len[ci].item()) - 1 for ci in range(N)]
    max_len = max(clip_lens)

    st = env.get_wav_state()
    obs_h10 = st.proprio_obs()[:N].unsqueeze(1).repeat(1, 10, 1)
    act_h10 = torch.zeros(N, 10, NUM_SLOTS, device=device)
    kappa_b = morph.kappa.to(device).unsqueeze(0).expand(N, -1)

    r_bp_buf = torch.zeros(max_len, N, 14, 3, device=device)
    ref_bp_buf = torch.zeros(max_len, N, 14, 3, device=device)
    r_quat_buf = torch.zeros(max_len, N, 4, device=device)
    ref_quat_buf = torch.zeros(max_len, N, 4, device=device)
    r_q_buf = torch.zeros(max_len, N, NUM_SLOTS, device=device)
    ref_q_buf = torch.zeros(max_len, N, NUM_SLOTS, device=device)
    alive_buf = torch.zeros(max_len, N, dtype=torch.bool, device=device)
    fell_flag = torch.zeros(N, dtype=torch.bool, device=device)
    still_alive = torch.ones(N, dtype=torch.bool, device=device)

    for t in range(max_len):
        st = env.get_wav_state()
        st_n = WAVState(
            q=st.q[:N],
            qd=st.qd[:N],
            root_pos=st.root_pos[:N],
            root_quat=st.root_quat[:N],
            root_lin_vel=st.root_lin_vel[:N],
            root_ang_vel=st.root_ang_vel[:N],
        )
        bp, _, _, _, _ = env.fk.forward_state_with_vel(st_n)
        f_cur = env.f[:N]
        r_bp_buf[t] = bp
        ref_bp_buf[t] = env.ref_body_p[f_cur]
        r_quat_buf[t] = st_n.root_quat
        ref_quat_buf[t] = env.ref_root_quat[f_cur]
        r_q_buf[t] = st_n.q
        ref_q_buf[t] = env._ref_q_slot[f_cur]
        for ci in range(N):
            if t < clip_lens[ci] and still_alive[ci]:
                alive_buf[t, ci] = True

        ref_w = env.get_ref_window(f_cur, st_n, deterministic=True)
        h_rec = torch.cat((obs_h10, act_h10), dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            a_n = wav.forward_actor(kappa_b, h_rec, ref_w).float()

        a_full = torch.zeros(env.num_envs, NUM_SLOTS, device=device)
        a_full[:N] = a_n * slot_mask.unsqueeze(0)
        out = env.step_canonical(a_full)
        st_next = out["state"]
        obs_h10 = torch.cat((obs_h10[:, 1:], st_next.proprio_obs()[:N].unsqueeze(1)), dim=1)
        act_h10 = torch.cat((act_h10[:, 1:], (a_n * slot_mask.unsqueeze(0)).unsqueeze(1)), dim=1)

        fell_flag |= out["term"][:N] & still_alive
        for ci in range(N):
            if t + 1 >= clip_lens[ci] or out["term"][ci]:
                still_alive[ci] = False
        if not still_alive.any():
            break

    episodes: List[EpisodeMetrics] = []
    for ci in range(N):
        T_c = clip_lens[ci]
        ep = compute_episode_metrics(
            clip_id=env.clip_names[ci],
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
    return aggregate_suite_metrics(suite_label, episodes)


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
    wav.eval()
    device = env.device
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)
    N = env.num_envs
    kappa_b = morph.kappa.to(device).unsqueeze(0).expand(N, -1)

    init_clips = torch.arange(N, device=device) % env.num_clips
    init_offs = torch.randint(0, 150, (N,), device=device)
    env.reset_to_clips(torch.arange(N, device=device), init_clips, start_offsets=init_offs)

    st = env.get_wav_state()
    obs_h10 = st.proprio_obs().unsqueeze(1).repeat(1, 10, 1)
    act_h10 = torch.zeros(N, 10, NUM_SLOTS, device=device)
    a_prev = torch.zeros(N, NUM_SLOTS, device=device)

    n_pd = int(round(N * pd_mix_frac))
    pd_mask = torch.zeros(N, dtype=torch.bool, device=device)
    if n_pd > 0:
        pd_mask[:n_pd] = True

    ep_s = [[] for _ in range(N)]
    ep_o = [[] for _ in range(N)]
    ep_b = [[] for _ in range(N)]
    ep_ap = [[] for _ in range(N)]
    ep_a = [[] for _ in range(N)]
    ep_f = [[] for _ in range(N)]
    ep_c = [[] for _ in range(N)]

    def flush(ei: int) -> None:
        if len(ep_s[ei]) >= 2:
            L = len(ep_s[ei])
            buf.add_episode(
                torch.stack(ep_s[ei]),
                torch.stack(ep_o[ei]),
                torch.stack(ep_b[ei]),
                torch.stack(ep_ap[ei]),
                torch.stack(ep_a[ei]),
                torch.zeros(L, 87, device=device),
                torch.stack(ep_f[ei]),
                torch.stack(ep_c[ei]),
            )
        ep_s[ei].clear(); ep_o[ei].clear(); ep_b[ei].clear()
        ep_ap[ei].clear(); ep_a[ei].clear(); ep_f[ei].clear(); ep_c[ei].clear()

    collected = 0
    while collected < step_budget:
        f_cur = env.f.clone()
        c_cur = env.clip_id_of_frame[f_cur].clone()
        ref_w = env.get_ref_window(f_cur, st, deterministic=True)
        h_rec = torch.cat((obs_h10, act_h10), dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            a_wav = wav.forward_actor(kappa_b, h_rec, ref_w).float()
        if n_pd > 0:
            a_pd = env.get_pd_ref_action_canonical(noise_std=0.0)
            a_act = torch.where(pd_mask.unsqueeze(-1), a_pd, a_wav)
        else:
            a_act = a_wav
        if expl_noise > 0.0:
            a_act = a_act + torch.randn_like(a_act) * expl_noise
        a_act = a_act * slot_mask.unsqueeze(0)

        sv = st.pack_vector()
        obs = st.proprio_obs()
        bs = st.base_state_token(morph.length_scale)
        take = min(N, step_budget - collected)
        for ei in range(take):
            ep_s[ei].append(sv[ei].clone())
            ep_o[ei].append(obs[ei].clone())
            ep_b[ei].append(bs[ei].clone())
            ep_ap[ei].append(a_prev[ei].clone())
            ep_a[ei].append(a_act[ei].clone())
            ep_f[ei].append(f_cur[ei].clone())
            ep_c[ei].append(c_cur[ei].clone())
        collected += take

        out = env.step_canonical(a_act)
        a_prev = a_act.clone()
        done_ids = out["done"].nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            st_n = out["state"]
            sv_n = st_n.pack_vector()
            obs_n = st_n.proprio_obs()
            bs_n = st_n.base_state_token(morph.length_scale)
            f_n = out["f"]
            c_n = out["clip_id"]
            for ei in done_ids.tolist():
                if ei < take:
                    ep_s[ei].append(sv_n[ei].clone())
                    ep_o[ei].append(obs_n[ei].clone())
                    ep_b[ei].append(bs_n[ei].clone())
                    ep_ap[ei].append(a_prev[ei].clone())
                    ep_a[ei].append(torch.zeros_like(a_act[ei]))
                    ep_f[ei].append(f_n[ei].clone())
                    ep_c[ei].append(c_n[ei].clone())
                flush(ei)
            rand_c = torch.randint(0, env.num_clips, (done_ids.numel(),), device=device)
            rand_off = torch.randint(0, 250, (done_ids.numel(),), device=device)
            env.reset_to_clips(done_ids, rand_c, start_offsets=rand_off)
            st = env.get_wav_state()
            obs_h10 = torch.cat((obs_h10[:, 1:], st.proprio_obs().unsqueeze(1)), dim=1)
            act_h10 = torch.cat((act_h10[:, 1:], a_prev.unsqueeze(1)), dim=1)
            obs_h10[done_ids] = st.proprio_obs()[done_ids].unsqueeze(1).expand(-1, 10, -1)
            act_h10[done_ids] = 0.0
            a_prev[done_ids] = 0.0
        else:
            st = out["state"]
            obs_h10 = torch.cat((obs_h10[:, 1:], st.proprio_obs().unsqueeze(1)), dim=1)
            act_h10 = torch.cat((act_h10[:, 1:], a_prev.unsqueeze(1)), dim=1)

    for ei in range(N):
        flush(ei)
    assert collected <= step_budget
    return collected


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
) -> Dict[str, float]:
    """Stage 2: Update URA internal Action Role (4.64M) & Value Head (0.91M) via T=32 BPTT."""
    device = env.device
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)
    kappa_r = morph.kappa.to(device)
    length_scale = morph.length_scale
    fk = env.fk
    rew_cfg = RewardConfig()

    ret_vals, val_losses = [], []
    for _ in range(num_steps):
        starts = buf.sample_imag_starts(batch_size=batch_size, hist_len=50, pm_hist_len=10)
        if starts is None:
            break
        B = starts["state_0"].shape[0]
        obs_hist = starts["obs_hist"]
        act_hist = starts["act_hist"]
        state = WAVState.unpack_vector(starts["state_0"])
        a_prev = starts["a_prev_0"]
        f0 = starts["frame_idx"]
        c0 = starts["clip_id"]
        c_end = env.clip_end[c0]
        kappa_b = kappa_r.unsqueeze(0).expand(B, -1)

        wav.set_role_trainable(context=False, world_model=False, action=True, value=False, aux_sysid=False)
        opt_actor.zero_grad(set_to_none=True)

        # Anchor horizontal xy at imagination start t=0 so pre-existing drift does not saturate d_0=1
        xy_shift_0 = torch.zeros(B, 1, 3, device=device)
        xy_shift_0[:, 0, :2] = (state.root_pos[:, :2] - env.ref_root_p[f0, :2]).detach()

        rewards_l, dones_l, clip_end_l = [], [], []
        val_inputs_l, v_steps_l = [], []

        for step_t in range(imag_horizon):
            ft = torch.minimum(f0 + step_t, c_end)
            ft1 = torch.minimum(f0 + step_t + 1, c_end)

            offsets = sample_ref_offsets(B, device, deterministic=False)
            fut = torch.minimum(ft.unsqueeze(-1) + offsets, c_end.unsqueeze(-1))
            ref_w = build_ref_window(
                env.ref_body_p[fut] + xy_shift_0.unsqueeze(1),
                env.ref_body_R[fut],
                env._ref_q_slot[fut],
                offsets,
                state.root_pos,
                state.root_quat,
                length_scale,
                slot_mask,
            )
            h_old, h_rec, _, _ = build_history_tokens(obs_hist, act_hist)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                a_t = wav.forward_actor(kappa_b, h_rec, ref_w).float()
            a_t = a_t * slot_mask.unsqueeze(0)
            a_step = (
                (a_t + torch.randn_like(a_t) * imag_action_noise) * slot_mask.unsqueeze(0)
                if imag_action_noise > 0.0
                else a_t
            )

            base_s = state.base_state_token(length_scale)
            ns = torch.zeros_like(base_s)
            ns[:, 0] = torch.randn(B, device=device) * (0.01 / length_scale)
            ns[:, 1:4] = torch.randn(B, 3, device=device) * (0.05 / length_scale)
            base_s_wm = base_s + ns

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                wm_ctx = wav.encode_wm_context(kappa_b, h_old, h_rec, base_s_wm)
                delta = wav.predict_delta_from_cache(wm_ctx, a_step, denormalize=True).float()
                h_old_p = wm_ctx["h_old_pooled"].float()
                m_sum = wm_ctx["morph_summary"].float()
                v_curr = wav.forward_value(h_old_p, state.proprio_obs(), base_s, ref_w, m_sum).float()

            val_inputs_l.append(
                (h_old_p.detach(), state.proprio_obs().detach(), base_s.detach(), ref_w.detach(), m_sum.detach())
            )
            v_steps_l.append(v_curr.detach())

            next_state = integrate_state(state, delta, slot_mask)
            bp, bq, _, bv, bw = fk.forward_state_with_vel(next_state)
            r_bp, r_bq, r_bv, r_bw = env.get_ref_step_targets(ft1)
            r_t, d_t, _ = compute_tracking_reward_and_done(
                bp, bq, bv, bw,
                r_bp + xy_shift_0,
                r_bq,
                r_bv,
                r_bw,
                next_state.q,
                morph.q_lo_slot,
                morph.q_hi_slot,
                a_t,
                a_prev,
                slot_mask,
                length_scale=length_scale,
                cfg=rew_cfg,
            )
            rewards_l.append(r_t)
            dones_l.append(d_t)
            clip_end_l.append((f0 + step_t + 1) >= c_end)

            state = next_state
            a_prev = a_t
            obs_hist = torch.cat((obs_hist[:, 1:], state.proprio_obs().unsqueeze(1)), dim=1)
            act_hist = torch.cat((act_hist[:, 1:], a_step.unsqueeze(1)), dim=1)

        # Terminal value bootstrap
        fT = torch.minimum(f0 + imag_horizon, c_end)
        offsets_T = sample_ref_offsets(B, device, deterministic=False)
        fut_T = torch.minimum(fT.unsqueeze(-1) + offsets_T, c_end.unsqueeze(-1))
        ref_w_T = build_ref_window(
            env.ref_body_p[fut_T] + xy_shift_0.unsqueeze(1),
            env.ref_body_R[fut_T],
            env._ref_q_slot[fut_T],
            offsets_T,
            state.root_pos,
            state.root_quat,
            length_scale,
            slot_mask,
        )
        h_old_T, h_rec_T, _, _ = build_history_tokens(obs_hist, act_hist)
        base_s_T = state.base_state_token(length_scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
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
        torch.nn.utils.clip_grad_norm_(list(wav.action_parameters()), grad_clip)
        opt_actor.step()
        ret_vals.append(float(J.mean().detach().item()))

        # Critic TD(lambda=0.95)
        wav.set_role_trainable(context=False, world_model=False, action=False, value=True, aux_sysid=False)
        opt_critic.zero_grad(set_to_none=True)
        td_targets = compute_td_lambda_targets(
            rewards.detach(), dones.detach(), v_steps, v_T.detach(),
            gamma=rew_cfg.gamma, td_lambda=rew_cfg.td_lambda,
        )
        T_v = len(val_inputs_l)
        B_v = val_inputs_l[0][0].shape[0]
        v_cat = [torch.cat([inp[i] for inp in val_inputs_l], dim=0) for i in range(5)]
        v_preds = wav.forward_value(*v_cat).view(T_v, B_v)
        loss_v = F.mse_loss(v_preds, td_targets)
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(list(wav.value_parameters()), grad_clip)
        opt_critic.step()
        val_losses.append(float(loss_v.detach().item()))

    return {
        "imag_return": sum(ret_vals) / max(len(ret_vals), 1),
        "val_loss": sum(val_losses) / max(len(val_losses), 1),
        "policy_steps": len(ret_vals),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--robot_id", default="fourier_n1")
    p.add_argument("--wav_ckpt", required=True)
    p.add_argument("--label", default="wav_cross_66_6000")
    p.add_argument("--eval_only", action="store_true")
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
    wav_cfg = WAVConfig(**ck["wav_cfg"]) if "wav_cfg" in ck else WAVConfig()
    wav = WAVTransformer(wav_cfg).to(device)
    wav.load_state_dict(ck["state_dict"])

    env = UnseenTargetEnv(robot_id=args.robot_id, num_envs=10, device=device, seed=args.seed)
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
            "zero_shot": zs.summary_dict(),
            "zero_shot_per_clip": [e.to_dict() for e in zs.per_clip],
        }
        with open(os.path.join(args.save_dir, f"zeroshot_{args.label}.json"), "w") as f:
            json.dump(rep, f, indent=2)
        env.close()
        return

    train_ctx = not args.frozen_context
    wm_params = (
        list(wav.context_parameters()) + list(wav.world_model_parameters())
        if train_ctx
        else list(wav.world_model_parameters())
    )
    opt_wm = torch.optim.AdamW(wm_params, lr=args.lr_wm, weight_decay=1e-4)
    opt_actor = torch.optim.AdamW(list(wav.action_parameters()), lr=args.lr_actor, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(list(wav.value_parameters()), lr=args.lr_critic, weight_decay=1e-4)

    buf = TargetEpisodeBuffer(device=device)
    total_budget = int(round(args.budget_min * 60.0 * 50.0))
    base_per_round = total_budget // args.num_rounds
    rem = total_budget % args.num_rounds
    total_steps = 0
    round_logs = []
    milestone_evals: Dict[str, dict] = {}

    for rnd in range(1, args.num_rounds + 1):
        tr0 = time.perf_counter()
        step_b = base_per_round + (1 if rnd <= rem else 0)
        pd_mix = args.pd_mix_round1 if rnd == 1 else 0.0
        col = collect_unseen_rollouts(env, buf, wav, step_budget=step_b, expl_noise=args.expl_noise, pd_mix_frac=pd_mix)
        total_steps += col
        assert total_steps <= total_budget

        wm_pre = _eval_target_wm_nse(wav, buf, morph.kappa, slot_mask, morph.length_scale, horizons=(8, 32), batch_size=64)
        wav.set_role_trainable(context=train_ctx, world_model=True, action=False, value=False, aux_sysid=False)
        wm_tr = _calibrate_wm_on_target(
            wav, opt_wm, buf, morph.kappa, slot_mask, morph.length_scale,
            num_steps=args.wm_steps_per_round, batch_size=64, k_steps=8, grad_clip=1.0, use_bf16=True,
        )
        wm_post = _eval_target_wm_nse(wav, buf, morph.kappa, slot_mask, morph.length_scale, horizons=(8, 32), batch_size=64)

        pol_tr = imagination_update_ura_actor(
            wav, opt_actor, opt_critic, buf, env,
            num_steps=args.policy_steps_per_round, batch_size=32, imag_horizon=32, imag_action_noise=0.05,
        )

        rec = {
            "round": rnd,
            "steps_collected": col,
            "total_steps": total_steps,
            "wall_s": round(time.perf_counter() - tr0, 2),
            "wm_pre": {k: round(v, 5) for k, v in wm_pre.items()},
            "wm_post": {k: round(v, 5) for k, v in wm_post.items()},
            "wm_train": wm_tr,
            "policy_train": pol_tr,
        }
        if total_steps == 12000 or rnd == args.num_rounds:
            ev = evaluate_ura_actor_on_unseen(wav, env, suite_label=f"{args.robot_id}_unseen5")
            tag = "4min_12k" if total_steps == 12000 else f"{args.budget_min:.0f}min_{total_steps}"
            milestone_evals[tag] = {"summary": ev.summary_dict(), "per_clip": [e.to_dict() for e in ev.per_clip]}
            rec["eval_tag"] = tag
            rec["eval"] = ev.summary_dict()
            print(
                "[EVAL %s | %s | rnd %d/%d st=%d] Succ=%.1f%% Fall=%.1f%% Comp=%.1f%% MPJPE=%.2fcm G-MPJPE=%.2fcm JMAE=%.4f | WM32 %.4f->%.4f"
                % (tag, args.label, rnd, args.num_rounds, total_steps, ev.success_rate_pct, ev.fall_rate_pct, ev.completion_pct, ev.mpjpe_cm, ev.g_mpjpe_cm, ev.joint_mae_rad, wm_pre["target_nse_32"], wm_post["target_nse_32"]),
                flush=True,
            )
        else:
            print(
                "[Rnd %d/%d | %s] st=%d/%d (%.1fs) WM32 %.4f->%.4f imag_J=%.2f"
                % (rnd, args.num_rounds, args.label, total_steps, total_budget, rec["wall_s"], wm_pre["target_nse_32"], wm_post["target_nse_32"], pol_tr["imag_return"]),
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
    torch.save({"wav_cfg": vars(wav_cfg), "state_dict": wav.state_dict(), "args": vars(args)}, os.path.join(args.save_dir, "adapted_wav.pt"))
    env.close()


if __name__ == "__main__":
    main()
