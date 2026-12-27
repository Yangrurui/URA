"""Repeat the aged dance or held-out gate, keeping every trial and per-clip outcome."""

import argparse
import json
import os
from pathlib import Path

import torch

import ura
from ura.bench.baselines import evaluate_policy_on_clips
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import load_partymimic_policy

DATA = Path("/root/autodl-tmp/URA-repro-data")
RUNS = {
    "hard_dance": DATA / "adapt_results/batch4_suite_b_generalist/ura_cross",
    "held_out": DATA / "phase4/step2_evals/suite_b_generalist_6000",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    suite = os.getenv("URA_REPEAT_SUITE", "hard_dance")
    gate = "passed_6_4_held_out" if suite == "held_out" else "passed_5_4"
    run = RUNS[suite]
    reported = json.loads((run / "adapt_report.json").read_text())["after"][suite]
    policy, _ = load_partymimic_policy()
    checkpoint = torch.load(run / "adapted_policy.pt", map_location="cuda:0", weights_only=False)
    policy.load_state_dict(checkpoint["pm_pi_state_dict"], strict=True)
    policy.eval()
    trials = []
    for i in range(args.repeats):
        torch.manual_seed(0)
        score = evaluate_policy_on_clips(
            policy, get_suite_clips(suite), suite, "suite_b_aged", device="cuda:0", estimator_mode="clean", seed=0,
        )
        if suite == "held_out":
            passed = round(score.completion_pct, 2) >= 88 and round(score.fall_rate_pct, 2) <= 20
        else:
            passed = abs(score.completion_pct - reported["completion_pct"]) <= 10 and abs(score.mpjpe_cm - reported["mpjpe_cm"]) <= 1.5
        trials.append({**score.summary_dict(), gate: passed, "per_clip": [e.to_dict() for e in score.per_clip]})
        print(i, passed, score.completion_pct, score.fall_rate_pct, score.mpjpe_cm, score.g_mpjpe_cm, flush=True)
    result = dict(source=ura.__file__, device=os.getenv("CUDA_VISIBLE_DEVICES"), reported=reported, trials=trials)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
