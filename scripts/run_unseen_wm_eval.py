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

try:
    import warp as wp
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
except ImportError:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.paths import ensure_partymimic_on_path

ensure_partymimic_on_path()

from ura.adapt.collection import collect_zoo
from ura.adapt.ura_adapt import TargetEpisodeBuffer, _calibrate_wm_on_target, _eval_target_wm_nse, _metric_text
from ura.model import WAVConfig, WAVTransformer
from ura.train.pretrain_envs import ZooRobotPretrainEnv


@torch.no_grad()
def collect_zoo_buf(env: ZooRobotPretrainEnv, n_steps: int, noise_std: float = 0.05) -> TargetEpisodeBuffer:
    buf = TargetEpisodeBuffer(device=env.device)
    collect_zoo(env, buf, n_steps, noise_std)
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
        "train_transitions": train_buf.transition_count,
        "test_transitions": test_buf.transition_count,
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
            wav = WAVTransformer.from_checkpoint(ck, device)

        torch.manual_seed(0)
        zs = _eval_target_wm_nse(
            wav, test_buf, morph.kappa, slot_mask, morph.length_scale,
            horizons=(8, 32), batch_size=128, use_bf16=True,
        )
        # SPEC §5.1: unseen morphology calibration unfreezes Context + WM (8.86M), k=8, beta=0
        wav.set_role_trainable(context=True, world_model=True, action=False, value=False, aux_sysid=False)
        opt = torch.optim.AdamW(wav.calibration_parameters(), lr=4.8e-5, weight_decay=1e-4)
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
            "[%s | %-18s] ZS NSE32=%s Leg32=%s -> CAL NSE32=%s Leg32=%s"
            % (args.robot_id, name, _metric_text(zs), _metric_text(zs, "target_leg_rmse_32"), _metric_text(cal), _metric_text(cal, "target_leg_rmse_32")),
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    with open(args.out_path, "w") as f:
        json.dump(res, f, indent=2)
    env.close()


if __name__ == "__main__":
    main()
