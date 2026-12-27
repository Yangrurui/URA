"""Solve the very same assembled contacts twice with Warp and once with the candidate.

Each branch starts from qacc_warmstart, and all active outputs are rebuilt at
entry. Only the last branch is integrated. Time excludes copies and assertions.
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp
from mujoco_warp._src import solver

from check_newton import make_env
from ura.bench import _small_step


def time_and_copy(data, fn, *args):
    a, b = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
    a.record()
    fn(*args)
    b.record()
    fields = (data.qacc, data.efc.Ma, data.qfrc_constraint, data.solver_niter, data.nefc)
    return a, b, torch.cat([wp.to_torch(x).reshape(data.nworld, -1) for x in fields], dim=1)


def compare(samples):
    records = torch.stack(samples)
    base = records[:, 0]
    assert torch.isfinite(records).all()
    fields = dict(qacc=slice(0, 31), Ma=slice(31, 62), qfrc=slice(62, 93), niter=slice(93, 94))
    diff = {}
    for j, key in enumerate(("repeat", "candidate"), start=1):
        delta = (base - records[:, j]).abs()
        diff[key] = {}
        for name, idx in fields.items():
            error = delta[..., idx].amax(-1)
            diff[key][name] = dict(different=int(error.count_nonzero()), max_abs=error.max().item())
    return dict(solves=base.shape[0] * base.shape[1], max_rows=int(base[..., -1].max()),
                max_iterations=int(base[..., -2].max()), differences=diff)


@contextmanager
def ordered_changes(enabled, env):
    """Diagnostic only. Hold the order of Warp atomic appends fixed in all three solves."""
    if not enabled:
        yield
        return
    cols = torch.arange(env._sim_env.sim.wp_data.njmax, device=env.device)
    launch = wp.launch
    track = solver._update_constraint_efc(True)
    hits = []

    def ordered(kernel, *args, **kwargs):
        ret = launch(kernel, *args, **kwargs)
        if kernel is track:
            hits.append(True)
            ids, count = (wp.to_torch(x) for x in kwargs["outputs"][2:4])
            keys = torch.where(cols < count[:, None], ids, ids.shape[1])
            ids.copy_(keys.sort().values)
        return ret

    with patch.object(wp, "launch", ordered):
        yield
    # Two reference loops, one candidate loop and its unrolled prefix.
    assert len(hits) == env._decimation * (3 + env._dynamics.prefix), len(hits)


def capture_solver(snapshots):
    fast = _small_step.AdamStep.solve

    def diagnose(step):
        m, d = step.m, step.d
        ref = time_and_copy(d, solver.solve, m, d)
        repeat = time_and_copy(d, solver.solve, m, d)
        other = time_and_copy(d, fast, step)
        snapshots.append((ref, repeat, other))

    return patch.object(_small_step.AdamStep, "solve", diagnose)


@torch.no_grad()
def check(width, steps, trace, ordered):
    env = make_env(width)
    times = [0.] * 3
    samples, snapshots = [], []
    with capture_solver(snapshots), ordered_changes(ordered, env):
        for i in range(steps + 3):
            if i % 47 == 46:
                env.reset()
            act = torch.randn(width, 25, device=env.device) * (0.5 if i % 31 else 1.5)
            env.step(act)
            if i < 3:
                continue
            assert len(snapshots) == 4 and env._dynamics is not None
            snapshots[-1][-1][1].synchronize()
            for triple in snapshots:
                samples.append(torch.stack([x for a, b, x in triple]))
                for j, (start, end, _) in enumerate(triple):
                    times[j] += start.elapsed_time(end)
            if trace and width == 2 and i == 3:
                from profile_operators import trace as record
                with record("contact_newton"):
                    for _ in range(10):
                        env.step(torch.zeros_like(act))
    report = compare(samples)
    if ordered:
        for group in report["differences"].values():
            assert all(x["different"] == 0 for x in group.values()), group
    return dict(width=width, ordered=ordered, substeps=len(samples), total_ms=times, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--ordered", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    results = [check(n, args.steps, args.trace, args.ordered) for n in (1, 2)]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results)
