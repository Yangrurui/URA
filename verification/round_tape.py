"""Record or replay complete target episodes and RNG states without altering either trainer."""

import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.run_ura_adapt import main
from ura.adapt import ura_adapt as adapt


def profile():
    timings = {}

    def timed(fn, samples):
        def measure(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - start)
            return result

        return measure

    with ExitStack() as stack:
        for name in ("evaluate_policy_on_suite", "_collect_target_rollouts", "_eval_target_wm_nse",
                     "_calibrate_wm_on_target", "_imagination_policy_and_critic_update"):
            timings[name] = []
            stack.enter_context(patch.object(adapt, name, timed(getattr(adapt, name), timings[name])))
        main()
    Path("stages.json").write_text(json.dumps(timings, indent=2, allow_nan=False))


def run():
    mode = os.environ["URA_TAPE_MODE"]
    if mode == "profile":
        return profile()
    directory = Path(os.environ["URA_TAPE_DIR"])
    if mode not in {"record", "replay"}:
        raise ValueError(mode)
    if mode == "record":
        directory.mkdir()
    collect = adapt._collect_target_rollouts
    round_index = 0

    def taped(env, buf, *args, **kwargs):
        nonlocal round_index
        round_index += 1
        path = directory / f"round_{round_index}.pt"
        if mode == "record":
            start = len(buf.episodes)
            count = collect(env, buf, *args, **kwargs)
            record = dict(episodes=buf.episodes[start:], gpu=torch.cuda.get_rng_state(), cpu=torch.get_rng_state())
            assert count == sum(len(ep["obs"]) - 1 for ep in record["episodes"])
            torch.save(record, path)
            return count
        record = torch.load(path, map_location="cpu", weights_only=True)
        fields = ("state_vec", "obs", "base_state", "a_prev", "action", "pm_obs", "frame_idx", "clip_id")
        for episode in record["episodes"]:
            buf.add_episode(*(episode[k] for k in fields))
        torch.set_rng_state(record["cpu"])
        torch.cuda.set_rng_state(record["gpu"])
        count = sum(len(ep["obs"]) - 1 for ep in record["episodes"])
        assert count == kwargs["step_budget"]
        return count

    print("Round tapes", mode, directory, "model", adapt.__file__, flush=True)
    with patch.object(adapt, "_collect_target_rollouts", taped):
        main()


if __name__ == "__main__":
    run()
