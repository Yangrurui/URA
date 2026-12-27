"""Measure a full 32-step reference read workload, including the terminal value input."""

import argparse
import json
from pathlib import Path

import torch

from benchmark import measure
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import BlackBoxTargetEnv
from ura.interfaces import sample_ref_offsets


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.manual_seed(42)
    clips = [s for s in get_suite_clips("all_20") if s.clip_id == "dance1_subj2_peak20s"]
    env = BlackBoxTargetEnv(clips, "suite_a_worn", num_envs=2)
    end = env.get_reference_clip_length(0) - 1
    f = torch.randint(end, (32,), device="cuda")
    requests = []
    for t in range(33):
        ft = (f + t).clamp(max=end)
        if t < 32:
            requests.extend((ft, (ft + 1).clamp(max=end)))
        requests.append((ft[:, None] + sample_ref_offsets(32, "cuda")).flatten().clamp(max=end))

    def read():
        for indices in requests:
            env.get_reference_frames(indices)

    first = measure(read, n=9)
    print("reference_ms", first["median_ms"])
    torch.save(env.get_reference_frames(torch.cat(requests)), args.output.with_suffix(".pt"))
    args.output.write_text(json.dumps(first, indent=2) + "\n")


if __name__ == "__main__":
    main()
