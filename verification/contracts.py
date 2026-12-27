"""Compare actual argparse translations, robot specifications and layouts across two source trees."""

import argparse
import ast
import contextlib
import io
import json
import runpy
import sys
from dataclasses import asdict, fields
from pathlib import Path
from unittest.mock import patch

import torch

from ura.zoo.registry import build_zoo_morphology, list_all_robots


def parse_config(root, cli, target, args):
    with patch.object(sys, "argv", [cli, *args]), patch.object(sys, "path", sys.path.copy()):
        namespace = runpy.run_path(str(root / "scripts" / cli))
        captured = []
        namespace["main"].__globals__[target] = lambda cfg: captured.append(asdict(cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            namespace["main"]()
        return captured[0]


def declarations(root):
    with patch.object(sys, "path", sys.path.copy()):
        d = runpy.run_path(str(root / "ura/zoo/harvest_commercial.py"))
    return {
        key: d[key]
        for key in ("COMMERCIAL_SPECS", "SLOT_CANONICAL_AXIS", "DEFAULT_SLOT_LIMITS", "_ACTUATOR_GROUP_PARAMS")
    }


def check_cli(old, live):
    cases = [
        ("train_wav.py", "train_wav", ([], ["--no_bf16", "--rotate_after_eval", "--mode", "cross66"])),
        (
            "run_ura_adapt.py",
            "run_ura_adaptation",
            (
                [],
                ["--generalist"],
                ["--no_bf16", "--specialist_dance", "d"],
                ["--eval_suites", ""],
                ["--specialist_dance", "d", "--alpha_bc", "1", "--adapt_context", "--mode", "no_value"],
            ),
        ),
    ]
    for cli, target, flags in cases:
        for args in flags:
            assert parse_config(old, cli, target, args) == parse_config(live, cli, target, args)
    return sum(len(flags) for _, _, flags in cases)


def check_morphs():
    robots = list_all_robots()
    for name in robots:
        morph = build_zoo_morphology(name)
        assert len(morph.kappa) == 722 and torch.isfinite(morph.kappa).all(), name
        slots = list(morph.native_to_slot)
        assert len(slots) == len(set(slots)) == int(morph.slot_mask.sum()), name
        assert min(slots) >= 0 and max(slots) < 31, name
        assert (morph.action_scale_native >= 1e-8).all(), name
        assert all(
            torch.isfinite(getattr(morph, f.name)).all()
            for f in fields(morph)
            if torch.is_tensor(getattr(morph, f.name))
        ), name
    return len(robots)


def check_assets(root):
    from ura import morphology
    from ura.bench.clips import SUITES

    code = ast.parse((root / "ura/morphology.py").read_text())
    for robot in ("ADAM_V2", "UNITREE_G1"):
        for field in ("JOINT_TO_SLOT", "TRACKED_BODIES"):
            key = f"{robot}_{field}"
            original = next(n for n in code.body if isinstance(n, ast.AnnAssign) and n.target.id == key)
            value = ast.literal_eval(original.value)
            actual = getattr(morphology, key)
            assert value == actual and list(value) == list(actual), key
    original = runpy.run_path(str(root / "ura/bench/clips.py"))["SUITES"]
    assert list(original) == list(SUITES)
    for key, clips in original.items():
        assert list(map(asdict, clips)) == list(map(asdict, SUITES[key])), key
    return {name: len(clips) for name, clips in SUITES.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    live = Path(__file__).resolve().parents[1]
    a, b = declarations(args.baseline), declarations(live)
    for key in a:
        assert a[key] == b[key], key
    for old, new in zip(a["COMMERCIAL_SPECS"], b["COMMERCIAL_SPECS"], strict=True):
        assert list(old["joint_to_slot"].items()) == list(new["joint_to_slot"].items()), new["robot_id"]
    print(
        json.dumps(
            dict(
                identical_suites=check_assets(args.baseline),
                identical_cli_configs=check_cli(args.baseline, live),
                valid_morphologies=check_morphs(),
                identical_commercial_specs=len(b["COMMERCIAL_SPECS"]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
