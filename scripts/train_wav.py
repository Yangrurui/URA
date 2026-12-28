#!/usr/bin/env python3
"""CLI entrypoint for single-GPU or 6-GPU DDP pretraining of URA's WAV Transformer."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.cli import add_scalars
from ura.paths import PATHS
from ura.train.pretrain_wav import PretrainConfig, train_wav


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cross", "single", "cross66"], default="cross")
    add_scalars(p, PretrainConfig, "num_envs_zoo", "zoo_max_clips")
    p.add_argument("--robot_single", choices=["adam_v2", "unitree_g1"], default="adam_v2")
    add_scalars(p, PretrainConfig, "num_envs_adam", "num_envs_g1", "adam_max_clips", "total_updates",
                "warmup_collect_steps", "imag_start_upd", "k_warmup_1", "k_warmup_4",
                "collect_steps_per_update", "buffer_len", "wm_batch_size", "imag_batch_size",
                "wm_steps_per_iter", "imag_steps_per_iter", "imag_every", "beta_sysid", "lr_wm_base",
                "lr_act_base", "lr_val_base", "resample_spec_every", "log_every", "eval_every", "save_every")
    p.add_argument("--no_bf16", dest="use_bf16", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", type=str, default=str(PATHS.default_pretrain_dir))
    p.add_argument("--resume_ckpt", type=str, default=None)
    add_scalars(p, PretrainConfig, "resume_lr_peak", "resume_warmup_steps", "milestone_every")
    p.add_argument("--rotate_after_eval", action="store_true")
    options = vars(p.parse_args())
    cfg = PretrainConfig(**options)
    best = train_wav(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Pretraining complete. Checkpoint: {best}", flush=True)


if __name__ == "__main__":
    main()
