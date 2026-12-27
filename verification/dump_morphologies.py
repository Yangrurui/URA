"""Snapshot every field of the 68 nominal and seeded augmented robots, on CPU."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ura.zoo.registry import build_zoo_morphology, list_all_robots, sample_randomized_zoo_morphology


def compare_fields(key, actual, expected):
    assert actual.keys() == expected.keys()
    for field, value in actual.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, expected[field], rtol=0, atol=0, msg=f"{key}/{field}")
        else:
            assert value == expected[field], (key, field)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    expected = torch.load(args.file, weights_only=True) if args.verify else {}
    snapshot = {}
    for i, name in enumerate(list_all_robots()):
        nominal = build_zoo_morphology(name, device="cpu")
        augmented, _ = sample_randomized_zoo_morphology(name, device="cpu", rng=np.random.default_rng(100 + i))
        for label, morph in (("nominal", nominal), ("randomized", augmented)):
            key = name + "/" + label
            snapshot[key] = asdict(morph.to("cpu"))
            if args.verify:
                compare_fields(key, snapshot[key], expected[key])
    if args.verify:
        assert snapshot.keys() == expected.keys()
        print("Exact matches", len(snapshot), "descriptors,", len(snapshot[key]), "fields each")
    else:
        torch.save(snapshot, args.file)


if __name__ == "__main__":
    main()
