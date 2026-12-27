"""Check a deterministic training replay. Fresh simulation scores are deliberately separate."""

import argparse
import json
from pathlib import Path

import torch


def compare(left, right):
    def report(path):
        data = json.loads((path / "adapt_report.json").read_text())
        data["config"].pop("save_dir")
        for row in data["rounds"]:
            row.pop("round_wall_s")
        return data

    a, b = report(left), report(right)
    keys = ("config", "total_target_steps_used", "max_target_steps_budget")
    if any(a[key] != b[key] for key in keys):
        raise ValueError("Mismatched configurations or budgets")
    pairs = zip(a["rounds"], b["rounds"], strict=True)
    result = {"rounds": [x == y for x, y in pairs]}
    x, y = [torch.load(p / "adapted_policy.pt", weights_only=False, map_location="cpu") for p in (left, right)]
    for field in ("wav_state_dict", "pm_pi_state_dict"):
        if field not in x and field not in y:
            continue
        if x[field].keys() != y[field].keys():
            raise ValueError(f"Different tensors in {field}")
        errors = {}
        for name, first in x[field].items():
            second = y[field][name]
            if first.dtype != second.dtype or first.shape != second.shape:
                raise ValueError(f"Changed type or shape of {name}")
            if not (torch.isfinite(first).all() and torch.isfinite(second).all()):
                raise ValueError(f"Non-finite weights in {name}")
            if not torch.equal(first, second):
                errors[name] = (first.double() - second.double()).abs().max().item()
        result[field] = dict(total=len(x[field]), mismatched=len(errors), max_abs=max(errors.values(), default=0))
    result["passed"] = bool(result["rounds"]) and all(result["rounds"]) and all(
        not item["mismatched"] for k, item in result.items() if k.endswith("_state_dict")
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    comparison = compare(args.left, args.right)
    print(json.dumps(comparison, indent=2, allow_nan=False))
    raise SystemExit(0 if comparison["passed"] else 1)
