"""Validate recorded control commands, torque, physics time, readouts and partial resets."""

import argparse
import json
from pathlib import Path

import torch

from compare_aged import baseline
from compare_control import assert_snapshot
from ura import _rotations
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import BlackBoxTargetEnv
from ura.model import _bf16


def instrument(env):
    # Graph capture only runs Python once. Copy every tick to a separate device
    # slot and verify it *after* each replay, including the very first replay.
    control = env._control
    assert control is not None and env._graph_control is control
    ticks = torch.zeros((), device=env.device, dtype=torch.long)
    samples = []

    def measured(qpos, qvel, target, *args):
        torque = control(qpos, qvel, target, *args)
        ticks.add_(1)
        samples.append((qpos[:].clone(), qvel[:].clone(), target.clone(), torque.clone()))
        return torque

    env._graph_control = env._control = measured
    return ticks, samples


def check_torques(sim, samples, targets):
    """Replay each live motor input against the stock per-actuator implementation."""
    data = sim.sim.data
    restore = [x[:].clone() for x in (data.qpos, data.qvel, data.ctrl)]
    try:
        for (qpos, qvel, target, tau), expected in zip(samples, targets, strict=True):
            torch.testing.assert_close(target, expected, rtol=0, atol=0)
            data.qpos[:] = qpos
            data.qvel[:] = qvel
            sim.robot.set_joint_position_target(expected)
            sim.scene.write_data_to_sim()
            torch.testing.assert_close(data.ctrl[:], tau, rtol=0, atol=0)
    finally:
        data.qpos[:], data.qvel[:], data.ctrl[:] = restore


@torch.no_grad()
def check(path, profile, width, steps, require):
    torch.manual_seed(42)
    clips = get_suite_clips("all_20")[:2]
    env = BlackBoxTargetEnv(clips, profile, width, end_hold_frames=0)
    device = torch.device(env.device)
    op = _rotations.compile_rotation(device) if _bf16.supported(device) else None
    sim = env._sim_env
    data = sim.sim.data
    fused_torque = getattr(env._control, "fused_torque", False)
    ticks, samples = instrument(env)
    flags = sim.sim.wp_model.opt.disableflags
    skip_sensors = env._skip_unused_sensors()
    poisoned = 0
    scratch_steps = 0
    targets = []
    live = env.reset()
    other = baseline(path, env, targets)
    resets = 0
    for i in range(steps):
        if i % 35 == 9:
            ids = torch.arange(0, width, 2, device=env.device)
            offsets = torch.full_like(ids, 10**6)
            live = env.reset(start_offsets=offsets, env_ids=ids)
            other = baseline(path, env, targets)
            resets += 1
        previous, saved = live, live.clone()
        actual_pose, stock_pose = env.evaluation_pose(live), env.eval_mocap_state()
        before = data.time[:].clone()
        action = torch.randn((width, 25), device=env.device) * (i % 3)
        if env._step_graph is None:
            samples.clear()
        poison = skip_sensors and env._step_graph is not None
        if poison:
            data.sensordata[:].fill_(float("nan"))
            poisoned += 1
        if poison and getattr(env, "_dynamics", None) is not None:
            import warp as wp
            for key in ("qacc_smooth", "qLD", "qLDiagInv"):
                wp.to_torch(getattr(sim.sim.wp_data, key)).fill_(float("nan"))
            scratch_steps += 1
        targets.clear()
        with _rotations.using(op):
            live = env.step(action)
        stock = other.step(action)
        assert sim.sim.wp_model.opt.disableflags == flags
        if poison:
            # Warp forward() clears sensordata before dispatching optional sensors.
            assert not data.sensordata[:].count_nonzero()
            assert torch.isfinite(live.pm_obs).all()
        assert ticks.item() == env._decimation * (i + 1)
        assert len(samples) == len(targets) == env._decimation
        for _ in range(env._decimation):
            before.add_(env._physics_dt)
        torch.testing.assert_close(data.time[:], before, rtol=0, atol=0)
        assert_snapshot(previous, saved)
        torch.testing.assert_close(actual_pose, stock_pose, rtol=0, atol=0)
        assert_snapshot(live, stock)
        for key in ("_target_hist", "_backlash_state", "_a_prev_native", "_ep_step"):
            torch.testing.assert_close(getattr(env, key), getattr(other, key), rtol=0, atol=0)
        check_torques(sim, samples, targets)
    assert env._step_graph is not None
    specialized = env._dynamics is not None
    if require:
        assert specialized == (require == "fast" and width in (1, 2))
        assert (env._goals is not None) == (specialized and width == 2)
    checked_goals = 0
    if getattr(env, "_goals", None) is not None:
        ids = torch.arange(env._motion.num_frames, device=env.device)
        for group in ids.split(width):
            if len(group) < width:
                group = group.expand(width)
            expected = env._motion.goal(group, 1)
            torch.testing.assert_close(env._goals[group], expected, rtol=0, atol=0)
        checked_goals = len(ids)
    return dict(steps=steps, width=width, physics_ticks=ticks.item(), resets=resets,
                torques=ticks.item() * width * 25, fused_readout=op is not None, fused_torque=fused_torque,
                poison_steps=poisoned, scratch_poison_steps=scratch_steps, goals=checked_goals,
                specialized=specialized)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--require", choices=("fast", "stock"))
    args = parser.parse_args()
    cases = (("nominal", 1), ("suite_a_worn", 2), ("suite_b_aged", 1), ("suite_b_aged", 10))
    results = {f"{name}_{width}": check(args.original, name, width, args.steps, args.require)
               for name, width in cases}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results)
