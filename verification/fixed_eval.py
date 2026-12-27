"""Evaluate resumed weights on identical windows from two immutable target recordings."""

import argparse
import json
import math
from pathlib import Path

import torch

from benchmark import CHECKPOINT, replay
from ura.adapt.ura_adapt import TargetEpisodeBuffer
from ura.model import WAVConfig, WAVTransformer
from ura.model.rollout import open_loop, prediction_metrics
from ura.morphology import build_morphology
from ura.zoo.registry import build_zoo_morphology


def adam_tape(root):
    buf = TargetEpisodeBuffer()
    fields = ("state_vec", "obs", "base_state", "a_prev", "action", "pm_obs", "frame_idx", "clip_id")
    for index in range(1, 7):
        data = torch.load(root / f"round_{index}.pt", weights_only=True, map_location="cuda:0")
        for ep in data["episodes"]:
            buf.add_episode(*(ep[k] for k in fields))
    assert sum(len(ep["obs"]) - 1 for ep in buf.episodes) == 12000
    return buf


def score(model, morph, window):
    predicted = open_loop(model, window, morph.kappa, morph.slot_mask, morph.length_scale, True)
    values = prediction_metrics(predicted, window, morph.slot_mask, (1, 8, 32))
    assert all(map(math.isfinite, values.values()))
    return values


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="Validation directory with n1.pt, rounds_42, and checkpoint folders")
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    assert (args.root / "n1.pt").is_file() and not args.output.exists()
    torch.manual_seed(92)
    windows = {
        "adam_v2": (build_morphology("adam_v2", "cuda"), adam_tape(args.root / "rounds_42").sample_wm_windows(2048, 32)),
        "fourier_n1": (build_zoo_morphology("fourier_n1", "cuda"), replay(args.root / "n1.pt").sample_wm_windows(2048, 32)),
    }
    checkpoints = {"base": CHECKPOINT, **{k: args.root / k / "ckpt_latest.pt" for k in args.runs}}
    results = {}
    for key, path in checkpoints.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = WAVTransformer(WAVConfig(**ck["wav_cfg"])).cuda().eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        scores = {name: score(model, morph, batch) for name, (morph, batch) in windows.items()}
        results[key] = dict(update=ck["upd"], **scores)
        print(key, {name: s["nse_32"] for name, s in scores.items()}, flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
