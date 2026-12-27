"""Wall-clock attribution for a single Adam control step, with warmup."""

import argparse
import json
import time
from functools import wraps
from pathlib import Path

import torch

from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import BlackBoxTargetEnv, load_partymimic_policy


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--profile", default="suite_a_worn")
    args = p.parse_args()
    policy, _ = load_partymimic_policy()
    clips = [c for c in get_suite_clips("all_20") if c.clip_id == "dance1_subj2_peak20s"]
    env = BlackBoxTargetEnv(clips, args.profile, 2)
    sim = env._sim_env
    print("stateful", sim.pipe.stateful, "fast", sim._fast_obs_c is not None)
    times = {}

    def timer(name, f):
        @wraps(f)
        def timed(*a, **kw):
            t = time.perf_counter()
            result = f(*a, **kw)
            times[name] = times.get(name, 0.0) + time.perf_counter() - t
            return result

        return timed

    for obj, field in (
        (sim, "state"),
        (sim, "observe"),
        (env, "_build_step_output"),
        (env._mdp, "termination"),
        (sim.scene, "update"),
        (sim.sim, "step"),
        (sim.scene, "write_data_to_sim"),
        (sim.robot, "set_joint_position_target"),
        (env, "step"),
        (policy, "forward"),
    ):
        setattr(obj, field, timer(type(obj).__name__ + "." + field, getattr(obj, field)))
    out = env.reset()
    hist = out.pm_obs[:, None].expand(-1, 10, -1)
    for i in range(260):
        if i == 10:
            torch.cuda.synchronize()
            times.clear()
            start = time.perf_counter()
        act = policy(hist, out.pm_goal)
        out = env.step(act)
        hist = torch.cat((hist[:, 1:], out.pm_obs[:, None]), 1)
        if out.done.any():
            out = env.reset()
            hist = out.pm_obs[:, None].expand(-1, 10, -1)
    torch.cuda.synchronize()
    times["total"] = time.perf_counter() - start
    ms = {k: round(t * 4, 4) for k, t in times.items()}
    print(ms)
    args.out.write_text(json.dumps(ms, indent=2) + "\n")


if __name__ == "__main__":
    main()
