#!/usr/bin/env python3
"""CLI entrypoint for minute-scale URA adaptation & ablations."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.cli import add_scalars
from ura.paths import PATHS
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
    add_scalars(p, AdaptConfig, "budget_min", "num_rounds", "collect_num_envs", "collect_expl_noise",
                "wm_steps_per_round", "scratch_wm_steps_per_round", "policy_steps_per_round", "wm_batch_size",
                "imag_batch_size", "lr_wm", "lr_actor", "lr_critic")
    p.add_argument("--alpha_bc", type=float, default=None)
    p.add_argument("--adapt_context", action="store_true")
    p.add_argument("--reference_forcing", choices=["none", "xy", "xyz"], default="none")
    add_scalars(p, AdaptConfig, "imag_action_noise", "sigma_pos", "sigma_rot")
    p.add_argument("--no_bf16", dest="use_bf16", action="store_false")
    p.add_argument("--wav_ckpt", type=str, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_dir", type=str, default=str(PATHS.default_adapt_cli_dir))
    options = vars(p.parse_args())
    options.pop("generalist")  # Default behavior without a specialist clip.
    specialist = options["specialist_clip_id"] = options.pop("specialist_dance")
    if options["alpha_bc"] is None:
        options["alpha_bc"] = 0.0 if specialist is not None else 0.5
    options["eval_suites"] = tuple(s.strip() for s in options["eval_suites"].split(",") if s.strip())
    cfg = AdaptConfig(**options)
    run_ura_adaptation(cfg)


if __name__ == "__main__":
    main()
