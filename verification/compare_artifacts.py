"""Fail on incompatible policies or numerical drift outside the measured vectorization tolerances."""

import argparse
import json
from pathlib import Path

import torch


def load(path):
    return torch.load(path, weights_only=False, map_location="cpu")


def absolute_error(a, b):
    return float((a - b).abs().max())


def checkpoint_equality(left, right):
    a, b = (load(path / "adapted_policy.pt") for path in (left, right))
    counts = {}
    for key in ("wav_state_dict", "pm_pi_state_dict"):
        assert a[key].keys() == b[key].keys()
        for name, x in a[key].items():
            torch.testing.assert_close(x, b[key][name], rtol=0, atol=0, msg=name)
        counts[key] = len(a[key])
    return counts


def benchmark_errors(base, candidate, ref_before, ref_after):
    a, b = load(base), load(candidate)
    timing = [json.loads(p.with_suffix(".json").read_text()) for p in (base, candidate)]
    if "fixed_scores" in timing[0]:
        assert timing[0]["fixed_scores"] == timing[1]["fixed_scores"]
    x, y = load(ref_before), load(ref_after)
    assert a.keys() == b.keys() and x.keys() == y.keys()
    results = {name: [absolute_error(u, v) for u, v in zip(a[name], b[name], strict=True)] for name in ("delta", "fk")}
    results["actor"] = absolute_error(a["actor"], b["actor"])
    results["reference"] = {field: absolute_error(x[field], y[field]) for field in x}
    results["resampled_metrics"] = {key: abs(v - b["nse"][key]) for key, v in a["nse"].items()}
    assert max(results["delta"]) < 1e-6
    assert max(results["fk"]) < 1e-5
    assert max(results["reference"].values()) < 1e-5
    assert results["actor"] == 0
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("old_policy")
    p.add_argument("new_policy")
    p.add_argument("candidate")
    a = p.parse_args()
    root = a.work
    count = checkpoint_equality(root / a.old_policy, root / a.new_policy)
    errors = benchmark_errors(
        root / "before.pt", root / f"{a.candidate}.pt", root / "original_ref.pt", root / f"{a.candidate}_ref.pt"
    )
    print(json.dumps(dict(identical_tensors=count, maximum_absolute_errors=errors), indent=2))


if __name__ == "__main__":
    main()
