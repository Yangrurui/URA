#!/usr/bin/env python3
"""Run 4-minute single-dance Model-Free PPO specialist baseline (strictly <= 12,000 steps)."""
from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.paths import ensure_partymimic_on_path

ensure_partymimic_on_path()
import torch
from ura.bench.baselines import evaluate_policy_on_clips, train_model_free_4min_ppo
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import load_partymimic_policy

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clip_id", required=True)
    p.add_argument("--suite", default="suite_a_worn")
    p.add_argument("--budget_min", type=float, default=4.0)
    p.add_argument("--num_rounds", type=int, default=6)
    p.add_argument("--bc_weight", type=float, default=0.0)
    p.add_argument("--estimator_mode", default="clean")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save_dir", required=True)
    args = p.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    all_clips = get_suite_clips("all_20")
    clips = [c for c in all_clips if c.clip_id == args.clip_id]
    assert len(clips) == 1, f"Unknown clip_id={args.clip_id}"

    device = "cuda:0"
    t0 = time.perf_counter()
    base_policy, _ = load_partymimic_policy(device=device)
    before = evaluate_policy_on_clips(base_policy, clips, args.clip_id, args.suite, device=device, estimator_mode="clean", seed=0)
    adapted, hist, steps_used = train_model_free_4min_ppo(
        base_policy=base_policy,
        train_clips=clips,
        profile_name=args.suite,
        budget_minutes=args.budget_min,
        num_rounds=args.num_rounds,
        device=device,
        estimator_mode=args.estimator_mode,
        bc_weight=args.bc_weight,
        seed=args.seed,
    )
    after = evaluate_policy_on_clips(adapted, clips, args.clip_id, args.suite, device=device, estimator_mode="clean", seed=0)
    report = {
        "clip_id": args.clip_id,
        "suite": args.suite,
        "steps_used": steps_used,
        "budget_min": args.budget_min,
        "num_rounds": args.num_rounds,
        "bc_weight": args.bc_weight,
        "seed": args.seed,
        "wall_s": round(time.perf_counter() - t0, 2),
        "before": before.summary_dict(),
        "after": after.summary_dict(),
        "after_per_clip": [e.to_dict() for e in after.per_clip],
        "train_history": hist,
    }
    with open(os.path.join(args.save_dir, "mfppo_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    torch.save(adapted.state_dict(), os.path.join(args.save_dir, "mfppo_policy.pt"))
    print(
        f"[MF-PPO | {args.suite} | {args.clip_id}] steps={steps_used} wall={report['wall_s']}s | "
        f"Fall {before.fall_rate_pct:.0f}%->{after.fall_rate_pct:.0f}% "
        f"Comp {before.completion_pct:.1f}%->{after.completion_pct:.1f}% "
        f"MPJPE {before.mpjpe_cm:.2f}->{after.mpjpe_cm:.2f}cm "
        f"G-MPJPE {before.g_mpjpe_cm:.2f}->{after.g_mpjpe_cm:.2f}cm",
        flush=True,
    )

if __name__ == "__main__":
    main()
