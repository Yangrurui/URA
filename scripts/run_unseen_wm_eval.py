#!/usr/bin/env python3
"""Reset-fixed unseen commercial humanoid WM scaling & 4-min calibration evaluator (Fourier N1 / PAL TALOS).

Fixes the episode reset omission noted in Audit 5 by calling env.reset_envs(done_ids)
and refreshing state after every done transition. Strictly privilege-free (beta=0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import torch
import warp as wp

wp.config.log_level = wp.LOG_WARNING
sys.path.insert(0, "/root/URA-repro")
sys.path.insert(0, "/root/PartyMimic/src")

from ura.adapt.ura_adapt import TargetEpisodeBuffer, _calibrate_wm_on_target, _eval_target_wm_nse
from ura.interfaces import NUM_SLOTS
from ura.model import WAVConfig, WAVTransformer
from ura.train.pretrain_envs import ZooRobotPretrainEnv


@torch.no_grad()
def collect_zoo_buf(env: ZooRobotPretrainEnv, n_steps: int, noise_std: float = 0.05) -> TargetEpisodeBuffer:
    device = env.device
    morph = env.morph
    buf = TargetEpisodeBuffer(device=device)
    env.reset_all()
    N = env.num_envs
    ep_s = [[] for _ in range(N)]
    ep_o = [[] for _ in range(N)]
    ep_b = [[] for _ in range(N)]
    ep_ap = [[] for _ in range(N)]
    ep_a = [[] for _ in range(N)]
    a_prev = torch.zeros(N, NUM_SLOTS, device=device)
    st = env.get_wav_state()
    collected = 0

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
                torch.zeros(L, dtype=torch.long, device=device),
                torch.zeros(L, dtype=torch.long, device=device),
            )
        ep_s[ei].clear()
        ep_o[ei].clear()
        ep_b[ei].clear()
        ep_ap[ei].clear()
        ep_a[ei].clear()

    while collected < n_steps:
        a = env.get_pd_ref_action_canonical(noise_std=noise_std)
        sv = st.pack_vector()
        obs = st.proprio_obs()
        bs = st.base_state_token(morph.length_scale)
        take = min(N, n_steps - collected)
        for ei in range(take):
            ep_s[ei].append(sv[ei].clone())
            ep_o[ei].append(obs[ei].clone())
            ep_b[ei].append(bs[ei].clone())
            ep_ap[ei].append(a_prev[ei].clone())
            ep_a[ei].append(a[ei].clone())
        collected += take

        out = env.step_canonical(a)
        a_prev = a.clone()
        done_ids = out["done"].nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            sv_n = out["state"].pack_vector()
            obs_n = out["state"].proprio_obs()
            bs_n = out["state"].base_state_token(morph.length_scale)
            for ei in done_ids.tolist():
                if ei < take:
                    ep_s[ei].append(sv_n[ei].clone())
                    ep_o[ei].append(obs_n[ei].clone())
                    ep_b[ei].append(bs_n[ei].clone())
                    ep_ap[ei].append(a_prev[ei].clone())
                    ep_a[ei].append(torch.zeros_like(a[ei]))
                flush(ei)
            # CRITICAL FIX: properly reset done environments and refresh WAVState!
            env.reset_envs(done_ids)
            a_prev[done_ids] = 0.0
            st = env.get_wav_state()
        else:
            st = out["state"]

    for ei in range(N):
        flush(ei)
    return buf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--robot_id", required=True, choices=["fourier_n1", "pal_talos"])
    p.add_argument("--models_json", required=True, help="JSON dict of {name: ckpt_path_or_null}")
    p.add_argument("--out_path", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cal_steps", type=int, default=100)
    args = p.parse_args()

    device = "cuda:0"
    env = ZooRobotPretrainEnv(
        robot_id=args.robot_id,
        num_envs=16,
        device=device,
        max_lafan_clips=16,
        randomize_nominal_spec=False,
        log_normal_noise_std=0.0,
        seed=args.seed,
    )
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)

    train_buf = collect_zoo_buf(env, 12000)
    test_buf = collect_zoo_buf(env, 4000)
    print(
        "[%s] reset-fixed buffers: train=%d (%d eps), test=%d (%d eps)"
        % (args.robot_id, train_buf.total_steps, len(train_buf.episodes), test_buf.total_steps, len(test_buf.episodes)),
        flush=True,
    )

    models = json.loads(args.models_json)
    res = {
        "robot_id": args.robot_id,
        "num_dof": env.entry.num_dof,
        "mass_kg": env.entry.mass,
        "reset_fixed": True,
        "train_steps": train_buf.total_steps,
        "train_episodes": len(train_buf.episodes),
        "test_steps": test_buf.total_steps,
        "test_episodes": len(test_buf.episodes),
        "results": {},
    }

    for name, path in models.items():
        torch.manual_seed(42)
        if path is None:
            wav = WAVTransformer(WAVConfig()).to(device)
            d_m, d_s = train_buf.compute_delta_stats(slot_mask)
            wav.delta_mean.copy_(d_m)
            wav.delta_std.copy_(d_s)
        else:
            ck = torch.load(path, map_location=device, weights_only=False)
            wav = WAVTransformer(WAVConfig(**ck["wav_cfg"])).to(device)
            wav.load_state_dict(ck["state_dict"])

        torch.manual_seed(0)
        zs = _eval_target_wm_nse(
            wav, test_buf, morph.kappa, slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=128, use_bf16=True,
        )
        # SPEC §5.1: unseen morphology calibration unfreezes Context + WM (8.86M), k=8, beta=0
        wav.set_role_trainable(context=True, world_model=True, action=False, value=False, aux_sysid=False)
        opt = torch.optim.AdamW(
            list(wav.context_parameters()) + list(wav.world_model_parameters()),
            lr=4.8e-5,
            weight_decay=1e-4,
        )
        _calibrate_wm_on_target(
            wav, opt, train_buf, morph.kappa, slot_mask, morph.length_scale,
            num_steps=args.cal_steps, batch_size=64, k_steps=8, grad_clip=1.0, use_bf16=True,
        )
        torch.manual_seed(0)
        cal = _eval_target_wm_nse(
            wav, test_buf, morph.kappa, slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=128, use_bf16=True,
        )
        res["results"][name] = {"zero_shot": zs, "after_4min_cal": cal}
        print(
            "[%s | %-18s] ZS NSE32=%.4f Leg32=%.4f -> CAL NSE32=%.4f Leg32=%.4f"
            % (args.robot_id, name, zs["target_nse_32"], zs["target_leg_rmse_32"], cal["target_nse_32"], cal["target_leg_rmse_32"]),
            flush=True,
        )

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "w") as f:
        json.dump(res, f, indent=2)
    env.close()


if __name__ == "__main__":
    main()
