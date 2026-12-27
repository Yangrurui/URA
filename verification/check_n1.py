"""Repeat the exact two Phase 4 N1 checkpoints. Save all five per-clip outcomes each time."""

import argparse
import json
from pathlib import Path

import torch

from scripts import run_step3_unseen_policy as step3
from ura.model import WAVConfig, WAVTransformer

ROOT = Path("/root/autodl-tmp/URA-repro-data/phase4")
CHECKPOINTS = {
    "zero": ROOT / "step2_cross66_long/ckpt_6000.pt",
    "adapted": ROOT / "step3_unseen_policy/cross66_6000_full/adapted_wav.pt",
}


def run(env, model):
    actions = []
    advance = env.step_canonical

    def traced(batch):
        actions.append(batch[:5].clone())
        return advance(batch)

    env.step_canonical = traced
    try:
        result = step3.evaluate_ura_actor_on_unseen(model, env, use_bf16=True)
    finally:
        env.step_canonical = advance
    metrics = result.summary_dict()
    metrics["per_clip"] = [e.to_dict() for e in result.per_clip]
    return metrics, torch.stack(actions).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    print(step3.__file__)
    models = {}
    for name, path in CHECKPOINTS.items():
        ck = torch.load(path, map_location="cuda:0", weights_only=False)
        model = WAVTransformer(WAVConfig(**ck["wav_cfg"])).cuda()
        model.load_state_dict(ck["state_dict"], strict=True)
        models[name] = model
    report, traces = [], {}
    for i in range(args.repeats):
        torch.manual_seed(42)
        env = step3.UnseenTargetEnv("fourier_n1", num_envs=8, device="cuda:0", seed=42)
        try:
            record = {}
            for name, model in models.items():
                record[name], traces[f"{name}_{i}"] = run(env, model)
                print(i, name, record[name]["success_rate_pct"], record[name]["mpjpe_cm"], flush=True)
            report.append(record)
            args.output.write_text(json.dumps({"source": step3.__file__, "trials": report}, indent=2) + "\n")
        finally:
            env.close()
    torch.save(traces, args.output.with_suffix(".pt"))


if __name__ == "__main__":
    main()
