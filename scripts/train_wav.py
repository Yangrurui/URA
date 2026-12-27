#!/usr/bin/env python3
"""CLI entrypoint for single-GPU or 6-GPU DDP pretraining of URA's WAV Transformer."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.train.pretrain_wav import PretrainConfig, train_wav


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cross", "single", "cross66"], default="cross")
    p.add_argument("--num_envs_zoo", type=int, default=256)
    p.add_argument("--zoo_max_clips", type=int, default=16)
    p.add_argument("--robot_single", choices=["adam_v2", "unitree_g1"], default="adam_v2")
    p.add_argument("--num_envs_adam", type=int, default=512)
    p.add_argument("--num_envs_g1", type=int, default=256)
    p.add_argument("--adam_max_clips", type=int, default=600)
    p.add_argument("--total_updates", type=int, default=3000)
    p.add_argument("--warmup_collect_steps", type=int, default=110)
    p.add_argument("--imag_start_upd", type=int, default=100)
    p.add_argument("--k_warmup_1", type=int, default=100)
    p.add_argument("--k_warmup_4", type=int, default=250)
    p.add_argument("--collect_steps_per_update", type=int, default=4)
    p.add_argument("--buffer_len", type=int, default=192)
    p.add_argument("--wm_batch_size", type=int, default=256)
    p.add_argument("--imag_batch_size", type=int, default=128)
    p.add_argument("--wm_steps_per_iter", type=int, default=2)
    p.add_argument("--imag_steps_per_iter", type=int, default=1)
    p.add_argument("--imag_every", type=int, default=1)
    p.add_argument("--beta_sysid", type=float, default=0.1)
    p.add_argument("--lr_wm_base", type=float, default=2e-4)
    p.add_argument("--lr_act_base", type=float, default=1e-4)
    p.add_argument("--lr_val_base", type=float, default=2e-4)
    p.add_argument("--resample_spec_every", type=int, default=150)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", type=str, default="/root/autodl-tmp/URA-repro-data/checkpoints/wav_cross")
    p.add_argument("--resume_ckpt", type=str, default=None)
    p.add_argument("--resume_lr_peak", type=float, default=0.6)
    p.add_argument("--resume_warmup_steps", type=int, default=50)
    p.add_argument("--milestone_every", type=int, default=0)
    p.add_argument("--rotate_after_eval", action="store_true")
    args = p.parse_args()

    cfg = PretrainConfig(
        mode=args.mode,
        robot_single=args.robot_single,
        num_envs_adam=args.num_envs_adam,
        num_envs_g1=args.num_envs_g1,
        num_envs_zoo=args.num_envs_zoo,
        zoo_max_clips=args.zoo_max_clips,
        adam_max_clips=args.adam_max_clips,
        total_updates=args.total_updates,
        warmup_collect_steps=args.warmup_collect_steps,
        imag_start_upd=args.imag_start_upd,
        k_warmup_1=args.k_warmup_1,
        k_warmup_4=args.k_warmup_4,
        collect_steps_per_update=args.collect_steps_per_update,
        buffer_len=args.buffer_len,
        wm_batch_size=args.wm_batch_size,
        imag_batch_size=args.imag_batch_size,
        wm_steps_per_iter=args.wm_steps_per_iter,
        imag_steps_per_iter=args.imag_steps_per_iter,
        imag_every=args.imag_every,
        beta_sysid=args.beta_sysid,
        lr_wm_base=args.lr_wm_base,
        lr_act_base=args.lr_act_base,
        lr_val_base=args.lr_val_base,
        resample_spec_every=args.resample_spec_every,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        use_bf16=not args.no_bf16,
        seed=args.seed,
        save_dir=args.save_dir,
        resume_ckpt=args.resume_ckpt,
        resume_lr_peak=args.resume_lr_peak,
        resume_warmup_steps=args.resume_warmup_steps,
        milestone_every=args.milestone_every,
        rotate_after_eval=args.rotate_after_eval,
    )
    best = train_wav(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"Pretraining complete. Checkpoint: {best}", flush=True)


if __name__ == "__main__":
    main()
