"""Drive both evaluators with one physical trajectory, retaining independent control and episode state."""

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

from check_aged import RUNS
from ura.bench.clips import get_suite_clips
from ura.bench.evaluation import Evaluation
from ura.bench.mismatch_env import BlackBoxTargetEnv, load_partymimic_policy


def baseline(path, env, targets):
    spec = importlib.util.spec_from_file_location("archived_ura", path / "ura/__init__.py")
    package = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    cls = import_module("archived_ura.bench.mismatch_env").BlackBoxTargetEnv
    other = object.__new__(cls)
    for key, val in vars(env).items():
        setattr(other, key, val.clone() if torch.is_tensor(val) else val)
    sim = env._sim_env
    # Execute the archived delay, backlash, history, termination and readout
    # code. A second physics integration would destroy the common input.
    other._sim_env = SimpleNamespace(
        sim=SimpleNamespace(step=lambda: None),
        robot=SimpleNamespace(set_joint_position_target=targets.append),
        scene=SimpleNamespace(write_data_to_sim=lambda: None, update=lambda dt: None),
        f=sim.f.clone(), a_prev=sim.a_prev.clone(), a_prev2=sim.a_prev2.clone(),
        state=sim.state, observe=sim.observe,
    )
    return other


def compare_controls(env, targets, record):
    sim = env._sim_env
    control = env._control
    assert control is not None

    def compare(qpos, qvel, target, *args):
        targets.append(target)
        sim.robot.set_joint_position_target(target)
        sim.scene.write_data_to_sim()
        torque = control(qpos, qvel, target, *args)
        record("torque", sim.sim.data.ctrl[:, :], torque)
        return torque

    env._control = compare


@torch.no_grad()
def run(path):
    errors = defaultdict(list)

    def record(name, a, b):
        assert a.shape == b.shape and a.dtype == b.dtype
        errors[name].append((a != b).count_nonzero())

    policy, _ = load_partymimic_policy()
    ckpt = torch.load(RUNS["held_out"] / "adapted_policy.pt", map_location="cuda:0", weights_only=False)
    policy.load_state_dict(ckpt["pm_pi_state_dict"])
    policy.eval()
    torch.manual_seed(0)
    clips = get_suite_clips("held_out")
    env = BlackBoxTargetEnv(clips, "suite_b_aged", len(clips), end_hold_frames=0, seed=0)
    live = env.reset(clip_indices=torch.arange(len(clips), device=env.device))
    lengths = [env.get_reference_clip_length(i) for i in range(len(clips))]
    trace = Evaluation([clip.clip_id for clip in clips], lengths, env.device)
    stock_targets, fast_targets = [], []
    old = baseline(path, env, stock_targets)
    compare_controls(env, fast_targets, record)
    stock = old._build_step_output()
    hist = live.pm_obs[:, None].expand(-1, 10, -1)
    old_hist = stock.pm_obs.unsqueeze(1).repeat(1, 10, 1)
    for _ in range(trace.max_steps):
        record("alive", ~stock.done, trace.active)
        pose = env.eval_mocap_state()
        act, old_act = policy(hist, live.pm_goal), policy(old_hist, stock.pm_goal)
        record("action", act, old_act)
        live, stock = env.step(act), old.step(old_act)
        assert len(stock_targets) == len(fast_targets) == env._decimation
        record("target", torch.stack(stock_targets), torch.stack(fast_targets))
        stock_targets.clear()
        fast_targets.clear()
        for key in ("_target_hist", "_backlash_state", "_a_prev_native", "_ep_step"):
            record(key, getattr(old, key), getattr(env, key))
        for key in ("obs_proprio", "base_state_est", "pm_obs", "pm_goal", "frame_idx", "done", "fell"):
            record(key, getattr(stock, key), getattr(live, key))
        record("wav_state", stock.wav_state_est.pack_vector(), live.wav_state_est.pack_vector())
        if trace.record(pose, live.fell):
            break
        hist = torch.cat((hist[:, 1:], live.pm_obs[:, None]), 1)
        old_hist = torch.cat((old_hist[:, 1:], stock.pm_obs.unsqueeze(1)), 1)
    record("final_fall", stock.fell, trace.fell)
    assert env._readout_graph is not None
    return dict(steps=len(trace.snapshots), physics_steps=len(errors["torque"]), clips=len(clips),
                torque_values=len(errors["torque"]) * act.numel(), fallen=trace.fell.tolist(),
                mismatches={k: torch.stack(v).sum().item() for k, v in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.original)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    assert not any(result["mismatches"].values())
