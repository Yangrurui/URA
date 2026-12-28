#!/usr/bin/env python3
"""Run Baseline 1 (Zero-Shot 250k Adam V2) and Baseline 2 (4-min Model-Free PPO) on s92.

Outputs structured JSON, 4-min buffers & checkpoints to /root/autodl-tmp/URA-repro-data/baselines/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.paths import PATHS, ensure_partymimic_on_path

ensure_partymimic_on_path()

import torch

from ura.bench.baselines import evaluate_policy_all_suites, train_model_free_4min_ppo
from ura.bench.clips import get_suite_clips
from ura.bench.collector import collect_blackbox_rollouts, rollout_plan
from ura.interfaces import CONTROL_DT
from ura.bench.mismatch_env import BlackBoxTargetEnv, load_partymimic_policy


def _serialize_suites(suites_dict: dict) -> dict:
    return {
        k: {
            "summary": v.summary_dict(),
            "per_clip": [e.to_dict() for e in v.per_clip],
        }
        for k, v in suites_dict.items()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out_dir", default=str(PATHS.default_baselines_dir))
    p.add_argument("--mode", choices=["all", "zeroshot", "mf_ppo", "collect_only"], default="all")
    p.add_argument("--profiles", default="nominal,suite_a_worn,suite_b_aged")
    p.add_argument("--budget_min", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    profiles = [x.strip() for x in args.profiles.split(",") if x.strip()]
    t0 = time.perf_counter()

    base_policy, _ = load_partymimic_policy(device=args.device)
    report: dict = {"seed": args.seed, "budget_min": args.budget_min, "zeroshot": {}, "mf_ppo": {}}

    if args.mode in ("all", "zeroshot"):
        for prof in profiles:
            ts = time.perf_counter()
            res = evaluate_policy_all_suites(
                base_policy,
                profile_name=prof,
                suites=("hard_dance", "agile", "held_out"),
                device=args.device,
                estimator_mode="clean",
                seed=args.seed,
            )
            report["zeroshot"][prof] = _serialize_suites(res)
            print(f"\n[Zero-Shot | {prof}] ({time.perf_counter()-ts:.1f}s)", flush=True)
            for sn, sm in res.items():
                print(
                    f"  {sn:10s}: Succ={sm.success_rate_pct:5.1f}% Fall={sm.fall_rate_pct:5.1f}% "
                    f"Comp={sm.completion_pct:5.1f}% | MPJPE={sm.mpjpe_cm:5.2f}cm "
                    f"G-MPJPE={sm.g_mpjpe_cm:6.2f}cm (P95={sm.g_mpjpe_p95_cm:6.2f}cm) "
                    f"J.MAE={sm.joint_mae_rad:.4f}rad EE={sm.ee_err_cm:5.2f}cm",
                    flush=True,
                )
        with open(os.path.join(args.out_dir, "zeroshot_results.json"), "w") as f:
            json.dump(report["zeroshot"], f, indent=2)

    if args.mode in ("all", "collect_only"):
        for prof in ("suite_a_worn", "suite_b_aged"):
            for tag, sname in (("core10", "core_10"), ("hard_dance", "hard_dance")):
                clips = get_suite_clips(sname)
                width, _ = rollout_plan(round(args.budget_min * 60 / CONTROL_DT), 1, len(clips))
                env = BlackBoxTargetEnv(
                    clips=clips,
                    profile=prof,
                    num_envs=width,
                    device=args.device,
                    estimator_mode="low",
                    seed=args.seed,
                )
                save_p = os.path.join(args.out_dir, f"buffer_4min_{prof}_{tag}.pt")
                buf = collect_blackbox_rollouts(
                    env=env,
                    policy_fn=lambda h, g: base_policy(h, g),
                    budget_minutes=args.budget_min,
                    exploration_std=0.0,
                    seed=args.seed,
                    save_path=save_p,
                )
                print(
                    f"[Collected 4-min buffer] {save_p} | steps={buf['meta']['total_steps']} "
                    f"eps={buf['meta']['num_episodes']} falls={int(buf['fell'].sum().item())}",
                    flush=True,
                )
                del env
                torch.cuda.empty_cache()

    if args.mode in ("all", "mf_ppo"):
        for prof in ("suite_a_worn", "suite_b_aged"):
            ts = time.perf_counter()
            adapted_gen, hist_gen, steps_gen = train_model_free_4min_ppo(
                base_policy=base_policy,
                train_clips=get_suite_clips("core_10"),
                profile_name=prof,
                budget_minutes=args.budget_min,
                num_rounds=4,
                device=args.device,
                estimator_mode="low",
                bc_weight=0.2,
                seed=args.seed,
            )
            res_gen = evaluate_policy_all_suites(
                adapted_gen,
                profile_name=prof,
                suites=("hard_dance", "agile", "held_out"),
                device=args.device,
                estimator_mode="clean",
                seed=args.seed,
            )
            torch.save(adapted_gen.state_dict(), os.path.join(args.out_dir, f"mf_ppo_4min_gen_{prof}.pt"))

            adapted_spec, hist_spec, steps_spec = train_model_free_4min_ppo(
                base_policy=base_policy,
                train_clips=get_suite_clips("hard_dance"),
                profile_name=prof,
                budget_minutes=args.budget_min,
                num_rounds=4,
                device=args.device,
                estimator_mode="low",
                bc_weight=0.0,
                seed=args.seed + 7,
            )
            res_spec = evaluate_policy_all_suites(
                adapted_spec,
                profile_name=prof,
                suites=("hard_dance", "held_out"),
                device=args.device,
                estimator_mode="clean",
                seed=args.seed,
            )
            torch.save(adapted_spec.state_dict(), os.path.join(args.out_dir, f"mf_ppo_4min_dance_{prof}.pt"))

            report["mf_ppo"][prof] = {
                "generalist": {
                    "steps_used": steps_gen,
                    "train_history": hist_gen,
                    "eval": _serialize_suites(res_gen),
                },
                "dance_specialist": {
                    "steps_used": steps_spec,
                    "train_history": hist_spec,
                    "eval": _serialize_suites(res_spec),
                },
            }
            print(f"\n[Model-Free PPO 4-min | {prof}] ({time.perf_counter()-ts:.1f}s)", flush=True)
            for label, rdict in (("Generalist (core_10)", res_gen), ("Dance-Spec (hard_dance)", res_spec)):
                print(f"  -- {label} --", flush=True)
                for sn, sm in rdict.items():
                    print(
                        f"    {sn:10s}: Succ={sm.success_rate_pct:5.1f}% Fall={sm.fall_rate_pct:5.1f}% "
                        f"Comp={sm.completion_pct:5.1f}% | MPJPE={sm.mpjpe_cm:5.2f}cm "
                        f"G-MPJPE={sm.g_mpjpe_cm:6.2f}cm (P95={sm.g_mpjpe_p95_cm:6.2f}cm) "
                        f"J.MAE={sm.joint_mae_rad:.4f}rad EE={sm.ee_err_cm:5.2f}cm",
                        flush=True,
                    )

        with open(os.path.join(args.out_dir, "mf_ppo_results.json"), "w") as f:
            json.dump(report["mf_ppo"], f, indent=2)

    out_all = os.path.join(args.out_dir, "baselines_full_report.json")
    with open(out_all, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full baseline report -> {out_all} (total wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
