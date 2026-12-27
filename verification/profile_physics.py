"""Time the four simulator calls inside each CUDA graph, including solver loops."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from unittest.mock import patch
from weakref import WeakKeyDictionary

import torch

from scripts.run_ura_adapt import main
from ura.bench.mismatch_env import BlackBoxTargetEnv


def stats(samples):
    samples = sorted(samples)
    return dict(n=len(samples), total_s=sum(samples) / 1000, median_ms=median(samples),
                p95_ms=samples[int(0.95 * len(samples))])


def run():
    advance = BlackBoxTargetEnv._advance
    step = BlackBoxTargetEnv.step
    markers = WeakKeyDictionary()
    times = defaultdict(list)
    calls = defaultdict(int)

    def timed_advance(env, action, capturing=False):
        if not capturing:
            return advance(env, action)
        sim = getattr(env, "_dynamics", None) or env._sim_env.sim
        integrate = sim.step
        pairs = []

        def timed_physics():
            # External event nodes must be recorded again on every replay.
            begin, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
            pairs.append((begin, end))
            begin.record()
            integrate()
            end.record()

        with patch.object(sim, "step", timed_physics):
            advance(env, action, capturing=True)
        assert len(pairs) == env._decimation
        markers[env] = pairs

    def timed_step(env, *args, **kwargs):
        phase = "collection" if env.num_envs == 2 else "evaluation"
        calls[phase] += 1
        out = step(env, *args, **kwargs)
        if env in markers:
            pairs = markers[env]
            pairs[-1][1].synchronize()
            times[phase].append(sum(a.elapsed_time(b) for a, b in pairs))
        return out

    with patch.object(BlackBoxTargetEnv, "_advance", timed_advance), patch.object(BlackBoxTargetEnv, "step", timed_step):
        main()
    assert calls["collection"] == 6000 and len(times["collection"]) == 5997
    report = {phase: dict(controls=calls[phase], **stats(values)) for phase, values in times.items()}
    Path("physics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    run()
