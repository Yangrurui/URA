"""Differential test against the unmodified per-actuator implementation at each physics tick."""

import argparse
import json
from pathlib import Path

import torch

from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import BlackBoxTargetEnv


@torch.no_grad()
def check(profile, steps):
    clips = get_suite_clips("all_20")[:2]
    env = BlackBoxTargetEnv(clips, profile, 16)
    sim = env._sim_env
    data = sim.sim.data
    control = env._control
    assert control is not None
    errors = []

    def compare(qpos, qvel, target, *args):
        sim.robot.set_joint_position_target(target)
        sim.scene.write_data_to_sim()
        torque = control(qpos, qvel, target, *args)
        errors.append((data.ctrl[:, :] - torque).abs().max())
        return torque

    env._control = compare
    out = env.reset()
    for i in range(steps):
        if i % 11 == 5:
            out = env.reset(env_ids=torch.arange(0, 16, 2, device="cuda"))
        previous, frozen = out, out.clone()
        out = env.step(torch.randn(16, 25, device="cuda") * (i % 4))
        assert_snapshot(previous, frozen)
        assert_snapshot(out, env._build_step_output())
        expected_frame = torch.minimum(previous.frame_idx + 1, env._clip_end)
        assert torch.equal(expected_frame, out.frame_idx)
        term = env._mdp.termination(sim.state(), expected_frame)
        assert torch.equal(out.fell, previous.fell | (term & ~previous.done))
        assert torch.equal(out.done, previous.done | term | (expected_frame >= env._clip_end))
        torch.testing.assert_close(out.pm_obs, sim.observe(), rtol=0, atol=0)
    max_abs = torch.stack(errors).max().item()
    return {"max_abs": max_abs, "physics_ticks": len(errors), "torques": len(errors) * 16 * 25}


def assert_snapshot(out, expected):
    for key, x in vars(out).items():
        y = getattr(expected, key)
        if key == "wav_state_est":
            x, y = x.pack_vector(), y.pack_vector()
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(921)
    result = {k: check(k, args.steps) for k in ("nominal", "suite_a_worn", "suite_b_aged")}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    assert all(row["max_abs"] == 0 for row in result.values())


if __name__ == "__main__":
    main()
