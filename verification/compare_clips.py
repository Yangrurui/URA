"""Check packed vs original LAFAN references over all held-out frames, including endpoints."""

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.run_step3_unseen_policy import UNSEEN_CLIP_SPECS
from ura.zoo.retarget import load_and_retarget_lafan34


def measure(robot, device, windows):
    start = time.perf_counter()
    result = load_and_retarget_lafan34(robot, device=device, clip_slices=windows)
    if device == "cuda":
        torch.cuda.synchronize()
    tensors = [x for x in vars(result).values() if torch.is_tensor(x) and x.ndim > 1]
    timing = dict(elapsed_s=time.perf_counter() - start, frames=len(result.root_pos),
                  tensor_bytes=sum(x.numel() * x.element_size() for x in tensors))
    return result, timing


def compare(robot, device):
    windows = [(i, lo, hi) for i, _, lo, hi in UNSEEN_CLIP_SPECS]
    full, before = measure(robot, device, None)
    small, after = measure(robot, device, windows)
    indices = []
    for i, lo, hi in windows:
        first, last = int(full.clip_starts[i]), int(full.clip_ends[i])
        indices.append(torch.arange(first + lo, min(first + hi, last + 1), device=device))
    a = torch.cat(indices)
    b = torch.cat([torch.arange(int(lo), int(hi) + 1, device=device)
                   for lo, hi in zip(small.clip_starts, small.clip_ends)])
    errors = {}
    for name, column in vars(full).items():
        if not torch.is_tensor(column) or column.ndim == 1:
            continue
        left, right = column[a], getattr(small, name)[b]
        errors[name] = float((left - right).abs().max())
        torch.testing.assert_close(left, right, rtol=0, atol=1e-5, msg=f"{robot}/{name}")
    return dict(full=before, packed=after, count=len(a), max_abs=errors)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    results = {}
    for robot in ("fourier_n1", "pal_talos"):
        results[robot] = compare(robot, args.device)
        print(robot, results[robot], flush=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
