"""Time the original PPO loop on-device with the exact same inputs as the parallel scan."""

import argparse
import ast
import json
from pathlib import Path

import torch

from benchmark import measure
from ura.bench.baselines import generalized_advantage


def original_loop(root):
    path = root / "ura/bench/baselines.py"
    tree = ast.parse(path.read_text())
    # Extract only the historical assignments and reverse loop. The policy and
    # physics are deliberately out of scope for this kernel benchmark.
    fn = next(n for n in tree.body if getattr(n, "name", None) == "train_model_free_4min_ppo")
    loop = next(n for n in ast.walk(fn) if isinstance(n, ast.For) and ast.unparse(n.target) == "t")
    signature = "def reference(rew, vals, ep_id, done, gamma, lam):"
    prelude = (
        "    T, device, gae = len(rew), rew.device, 0.0\n    adv, ret = torch.zeros_like(rew), torch.zeros_like(rew)"
    )
    lines = ["    " + line for line in ast.unparse(loop).splitlines()]
    ctx = {"torch": torch}
    exec("\n".join([signature, prelude, *lines, "    return adv, ret"]), ctx)
    return ctx["reference"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    serial = original_loop(args.baseline)
    torch.manual_seed(42)
    results = {}
    for n in (3000, 12000):
        episode = torch.arange(n, device="cuda") // 499
        done = torch.rand(n, device="cuda") < 0.015
        inputs = torch.randn(n, device="cuda"), torch.randn(n, device="cuda"), episode, done, 0.99, 0.95
        expected = serial(*inputs)
        actual = generalized_advantage(*inputs)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        result = dict(
            max_abs=max((x - y).abs().max().item() for x, y in zip(expected, actual)),
            serial=measure(lambda: serial(*inputs), 9),
            scan=measure(lambda: generalized_advantage(*inputs), 25),
        )
        results[n] = result
        print(n, result["max_abs"], result["serial"]["median_ms"], result["scan"]["median_ms"], flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
