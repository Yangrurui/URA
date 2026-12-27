"""Compare FK outputs and gradients for sequential versus trajectory evaluations."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

from ura import fk
from ura.interfaces import WAVState
from ura.zoo.registry import build_zoo_morphology


def errors(a, b):
    return [float((x - y).abs().max()) for x, y in zip(a, b)]


def test(kernel, data, batched):
    x = data.clone().requires_grad_()
    if batched:
        results = kernel.forward_state_with_vel(WAVState.unpack_vector(x.flatten(0, 1)))
    else:
        rows = [kernel.forward_state_with_vel(WAVState.unpack_vector(frame)) for frame in x]
        results = [torch.cat(y) for y in zip(*rows)]
    (grad,) = torch.autograd.grad(sum(v.square().sum() for v in results), x)
    return [v.detach() for v in results] + [grad]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("tape", type=Path)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location("ura.orig_fk", args.root / "ura/fk.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    results = {}
    tape = torch.load(args.tape, weights_only=True, map_location="cuda")
    data = torch.cat([e["state_vec"] for e in tape])[:1024].reshape(32, 32, 75)
    for name in ("adam_v2", "fourier_n1"):
        m = build_zoo_morphology(name, device="cuda")
        a, b = [mod.DifferentiableFK(m, device="cuda") for mod in (old, fk)]
        expected = test(a, data, False)
        results[name] = dict(
            pivot=any(b._has_jnt_p),
            max_ref=float(b._qref.abs().max()),
            old_batched=errors(expected, test(a, data, True)),
            new_step=errors(expected, test(b, data, False)),
            new_batched=errors(expected, test(b, data, True)),
        )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
