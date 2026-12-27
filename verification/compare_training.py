"""Compare all output tensors and logged training updates after replaying identical batches."""

import argparse
import json
from pathlib import Path

import torch


def load(path):
    ckpt = torch.load(path / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    rows = json.loads((path / "train_log.json").read_text())
    assert rows[-1]["upd"] == ckpt["upd"] and rows[-1]["nan_skips"] == 0
    return ckpt["state_dict"], rows


def compare(left, right):
    old, a = load(left)
    new, b = load(right)
    assert old.keys() == new.keys()
    assert all(torch.isfinite(x).all() for x in (*old.values(), *new.values()))
    unequal = {k: (x.double() - new[k].double()).abs().max().item() for k, x in old.items()
               if not torch.equal(x, new[k])}
    changes = []
    for x, y in zip(a, b, strict=True):
        assert x.keys() == y.keys() and x["upd"] == y["upd"]
        diff = {k: [v, y[k]] for k, v in x.items() if k != "elapsed_s" and v != y[k]}
        if diff:
            changes.append(dict(update=x["upd"], differences=diff))
    return dict(identical=len(old) - len(unequal), total=len(old), tensor_max_abs=unequal, log_changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["tensor_max_abs"] or result["log_changes"]:
        raise SystemExit(1)
