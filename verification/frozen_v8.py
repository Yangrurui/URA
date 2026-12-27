"""Cross-evaluate identical saved PM weights under both Adam physics paths. No learning."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from ura.adapt.ura_adapt import evaluate_policy_on_suite
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import AdamGeometry, BlackBoxTargetEnv
from ura.model import PartyMimicExternalBridge, WAVTransformer, _bf16

CLIP = "dance1_subj2_peak20s"


def policies(runs, original, seed):
    archived = "paired_old" if seed < 48 else "block_old"
    yield "paired_original", original / f"{archived}_{seed}"
    for key in ("v7", "v8"):
        yield f"paired_{key}", runs / f"paired_{key}_{seed}"
    for key in ("original", "v7", "stock", "v8"):
        yield f"confirm_{key}", runs / "confirm" / f"{key}_{seed}"


def evaluate(clips, bridge, model, geometry, fast):
    capture = BlackBoxTargetEnv._capture_step
    observed = []

    def record(env, action):
        capture(env, action)
        observed.append(env._dynamics is not None)

    torch.manual_seed(0)
    with patch.dict(os.environ, URA_SMALL_STEP=str(int(fast))), patch.object(BlackBoxTargetEnv, "_capture_step", record):
        score = evaluate_policy_on_suite(clips, CLIP, "suite_a_worn", "external_pm", bridge, model, geometry=geometry)
    assert observed == [fast], observed
    return dict(fast=fast, global_cm=score.g_mpjpe_cm, local_cm=score.mpjpe_cm,
                completion=score.completion_pct, fall=score.fall_rate_pct, success=score.success_rate_pct)


@torch.no_grad()
def run(args):
    seed = args.seed
    device = "cuda:0"
    torch.manual_seed(0)
    clips = [c for c in get_suite_clips("all_20") if c.clip_id == CLIP]
    assert len(clips) == 1
    inputs = list(policies(args.runs, args.archive, seed))
    config = json.loads((inputs[0][1] / "adapt_report.json").read_bytes())["config"]
    wav = WAVTransformer.from_checkpoint(torch.load(config["wav_ckpt"], map_location=device, weights_only=False), device)
    if not _bf16.prepare(wav):
        raise RuntimeError("This comparison requires the validated BF16 implementation")
    geometry = AdamGeometry(device)
    bridge = PartyMimicExternalBridge(ckpt_path=config["pm_ckpt"], morph=geometry.morph, device=device)
    bridge.pi.eval()
    report = {}
    for i, (name, directory) in enumerate(inputs):
        weights = directory / "adapted_policy.pt"
        with weights.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        check = torch.load(weights, map_location="cpu", weights_only=True)
        cfg = check["config"]
        assert cfg["seed"] == seed and cfg["specialist_clip_id"] == CLIP
        assert cfg["suite"] == "suite_a_worn" and cfg["policy_type"] == "external_pm" and cfg["estimator_mode"] == "clean"
        bridge.pi.load_state_dict(check["pm_pi_state_dict"], strict=True)
        wav.load_state_dict(check["wav_state_dict"], strict=True)
        # Counterbalance each weight's first and second visits and reverse across seeds.
        first = bool((seed + i) % 2)
        order = (first, not first, not first, first)
        visits = [evaluate(clips, bridge, wav, geometry, fast) for fast in order]
        report[name] = dict(sha256=digest, visits=visits)
        print(seed, name, [round(r["global_cm"], 3) for r in visits], flush=True)
    return dict(seed=seed, policies=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("archive", type=Path, help="Read-only validation directory")
    parser.add_argument("seed", type=int, choices=range(42, 60))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    results = run(args)
    with args.output.open("x") as f:
        print(json.dumps(results, indent=2, allow_nan=False), file=f)
