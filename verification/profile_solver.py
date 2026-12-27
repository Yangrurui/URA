"""Time stage boundaries inside the real captured substeps. Diagnostic run only."""

import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from statistics import median
from unittest.mock import patch
from weakref import WeakKeyDictionary

import torch
import warp as wp
from mujoco_warp._src import forward as dynamics

from scripts.run_ura_adapt import main
from ura.bench.mismatch_env import BlackBoxTargetEnv


def entry(points, label):
    ev = torch.cuda.Event(enable_timing=True, external=True)
    ev.record()
    points.append((label, ev))


def marked(fn, points, name):
    def call(*args, **kwargs):
        entry(points, name)
        return fn(*args, **kwargs)

    return call


def instrument(sim, capture, env, action):
    data = sim.wp_data
    counters = [wp.to_torch(x) for x in (data.solver_niter, data.nefc, data.nacon, data.overflow)]
    points, rows, timing = [], [], []
    integrate = sim.step
    # Run this same profiler against the frozen checkout, which lacks the
    # specialized modules. Keep old-package imports entirely independent.
    fast = find_spec("ura.bench._small_step") is not None

    def step(instance=None):
        points.clear()
        entry(points, "start")
        if instance is None:
            integrate()
        else:
            optimized(instance)
        entry(points, "end")
        timing.append(points.copy())
        rows.append(torch.cat(counters))

    smooth = dynamics.smooth
    # Each interval ends on entry to the next phase, including intervening housekeeping.
    phases = (
        (smooth, "kinematics"), (smooth, "com_pos"), (smooth, "crb"),
        (dynamics.collision_driver, "collision"), (dynamics.constraint, "make_constraint"),
        (smooth, "transmission"), (smooth, "com_vel"), (smooth, "rne"),
        (dynamics, "fwd_actuation"), (dynamics, "fwd_acceleration"),
        (dynamics.solver, "solve"), (dynamics, "implicit"),
    )
    if fast:
        from ura.bench._body_tree import BodyTree
        from ura.bench._drive import Drive
        from ura.bench._small_step import AdamStep

        optimized = AdamStep.step
        phases += ((BodyTree, "com_pos"), (BodyTree, "crb"), (BodyTree, "rne"),
                   (Drive, "forces"), (Drive, "fwd_acceleration"), (Drive, "implicit"), (AdamStep, "solve"))
    with ExitStack() as patches:
        for module, name in phases:
            patches.enter_context(patch.object(module, name, marked(getattr(module, name), points, name)))
        patches.enter_context(patch.object(sim, "step", step))
        if fast:
            patches.enter_context(patch.object(AdamStep, "step", step))
        capture(env, action)
    assert len(timing) == env._decimation
    return timing, rows


def distribution(samples):
    values = sorted(samples)
    return dict(n=len(values), total_s=sum(values) / 1e6, median_us=median(values),
                p95_us=values[int(0.95 * len(values))])


class Measurements:
    def __init__(self):
        self.calls = 0
        self.cost = defaultdict(list)
        self.hist = defaultdict(Counter)
        self.by_iters = defaultdict(list)

    def observe(self, n, timing, rows):
        observed = torch.stack(rows).cpu().tolist()
        for events, row in zip(timing, observed, strict=True):
            nit, nefc, nacon = max(row[:n]), max(row[n:2*n]), row[2*n]
            self.hist["max_iterations"][nit] += 1
            self.hist["max_constraints"][nefc] += 1
            self.hist["contacts_in_batch"][nacon] += 1
            self.hist["overflow"][max(row[2*n+1:])] += 1
            for (name, start), (_, end) in zip(events, events[1:]):
                us = start.elapsed_time(end) * 1000
                self.cost[name].append(us)
                if name == "solve":
                    self.by_iters[nit].append(us)

    def report(self):
        count = sum(self.hist["max_iterations"].values())
        assert count > 0 and self.hist["overflow"] == {0: count}
        return dict(controls=self.calls, substeps=count, hist=self.hist,
                    stages={k: distribution(v) for k, v in self.cost.items()},
                    solve_by_batch_iters={k: distribution(v) for k, v in self.by_iters.items()})


def run():
    capture, advance = BlackBoxTargetEnv._capture_step, BlackBoxTargetEnv.step
    timers = WeakKeyDictionary()
    samples = defaultdict(Measurements)

    def record(env, action):
        timers[env] = instrument(env._sim_env.sim, capture, env, action)

    def measure(env, *args, **kwargs):
        value = advance(env, *args, **kwargs)
        result = samples["collection" if env.num_envs == 2 else "evaluation"]
        result.calls += 1
        if env in timers:
            result.observe(env.num_envs, *timers[env])
        return value

    with patch.object(BlackBoxTargetEnv, "_capture_step", record), patch.object(BlackBoxTargetEnv, "step", measure):
        main()
    report = {k: x.report() for k, x in samples.items()}
    assert report["collection"]["substeps"] == 4 * 5997
    Path("solver.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for k, x in report.items():
        print(k, x["substeps"], {s: round(t["total_s"], 4) for s, t in x["stages"].items()})


if __name__ == "__main__":
    run()
