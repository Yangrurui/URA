#!/usr/bin/env python3
"""CLI entrypoint for minute-scale URA adaptation & ablations."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.adapt.ura_adapt import AdaptConfig, run_ura_adaptation


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        choices=["ura_cross_66", "ura_cross", "ura_single", "scratch_wm", "frozen_wm", "no_value"],
        default="ura_cross",
    )
    p.add_argument("--policy_type", choices=["external_pm", "ura_actor"], default="external_pm")
    p.add_argument("--suite", choices=["nominal", "suite_a_worn", "suite_b_aged"], default="suite_a_worn")
    p.add_argument("--estimator_mode", choices=["clean", "low", "high"], default="clean")
    p.add_argument("--adapt_clips_suite", type=str, default="hard_dance")
    p.add_argument("--eval_suites", type=str, default="hard_dance,agile,held_out")
    p.add_argument("--specialist_dance", type=str, default=None, help="Single clip_id for 4-min specialist mode (sets alpha_bc=0)")
    p.add_argument("--generalist", action="store_true", help="Enable TD3+BC anti-forgetting anchor (alpha_bc > 0)")
    p.add_argument("--budget_min", type=float, default=4.0)
    p.add_argument("--num_rounds", type=int, default=4)
    p.add_argument("--collect_num_envs", type=int, default=10)
    p.add_argument("--collect_expl_noise", type=float, default=0.0)
    p.add_argument("--wm_steps_per_round", type=int, default=20)
    p.add_argument("--scratch_wm_steps_per_round", type=int, default=80)
    p.add_argument("--policy_steps_per_round", type=int, default=30)
    p.add_argument("--wm_batch_size", type=int, default=64)
    p.add_argument("--imag_batch_size", type=int, default=32)
    p.add_argument("--lr_wm", type=float, default=4.8e-5)
    p.add_argument("--lr_actor", type=float, default=2.4e-5)
    p.add_argument("--lr_critic", type=float, default=4.8e-5)
    p.add_argument("--alpha_bc", type=float, default=None)
    p.add_argument("--adapt_context", action="store_true")
    p.add_argument("--reference_forcing", choices=["none", "xy", "xyz"], default="none")
    p.add_argument("--imag_action_noise", type=float, default=0.02)
    p.add_argument("--sigma_pos", type=float, default=0.3)
    p.add_argument("--sigma_rot", type=float, default=0.4)
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--wav_ckpt", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", type=str, default="/root/autodl-tmp/URA-repro-data/adapt_runs/run")
    args = p.parse_args()

    # Determine alpha_bc cleanly from specialist_dance / generalist / explicit override
    if args.alpha_bc is not None:
        alpha_bc = args.alpha_bc
    elif args.specialist_dance is not None:
        alpha_bc = 0.0
    elif args.generalist:
        alpha_bc = 0.5
    else:
        alpha_bc = 0.5

    eval_suites = tuple(s.strip() for s in args.eval_suites.split(",") if s.strip())
    cfg = AdaptConfig(
        mode=args.mode,
        policy_type=args.policy_type,
        suite=args.suite,
        estimator_mode=args.estimator_mode,
        adapt_clips_suite=args.adapt_clips_suite,
        eval_suites=eval_suites,
        specialist_clip_id=args.specialist_dance,
        budget_min=args.budget_min,
        num_rounds=args.num_rounds,
        collect_num_envs=args.collect_num_envs,
        collect_expl_noise=args.collect_expl_noise,
        wm_steps_per_round=args.wm_steps_per_round,
        scratch_wm_steps_per_round=args.scratch_wm_steps_per_round,
        policy_steps_per_round=args.policy_steps_per_round,
        wm_batch_size=args.wm_batch_size,
        imag_batch_size=args.imag_batch_size,
        lr_wm=args.lr_wm,
        lr_actor=args.lr_actor,
        lr_critic=args.lr_critic,
        alpha_bc=alpha_bc,
        adapt_context=args.adapt_context,
        reference_forcing=args.reference_forcing,
        imag_action_noise=args.imag_action_noise,
        sigma_pos=args.sigma_pos,
        sigma_rot=args.sigma_rot,
        use_bf16=not args.no_bf16,
        wav_ckpt=args.wav_ckpt,
        seed=args.seed,
        save_dir=args.save_dir,
    )
    run_ura_adaptation(cfg)


if __name__ == "__main__":
    main()
