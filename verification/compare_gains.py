"""Compare the vectorized controller against the stock actuators across gain resamples."""

import json
import sys
from pathlib import Path

import torch

from ura.train.pretrain_envs import AdamV2PretrainEnv


@torch.no_grad()
def check():
    env = AdamV2PretrainEnv(16, device="cuda:0", max_clips=8, randomize_nominal_spec=True, seed=42)
    sim = env.sim_env
    data = sim.sim.data
    errors = []
    previous = None
    for _ in range(6):
        env.resample_nominal_spec()
        env.reset_all()
        assert sim._fast_act is not None
        for _ in range(32):
            target = torch.randn(16, 25, device="cuda")
            sim.robot.set_joint_position_target(target)
            sim.scene.write_data_to_sim()
            actual = sim._fast_ctrl_c(data.qpos, data.qvel, target, None, None, None, 0, *sim._fast_act)
            errors.append((actual - data.ctrl[:, :]).abs().max())
            sim.sim.step()
            sim.scene.update(env._physics_dt)
        gains = sim._fast_act[3]
        assert previous is None or not torch.equal(gains, previous)
        previous = gains
    return {"specs": 6, "torques": len(errors) * 16 * 25, "max_abs": torch.stack(errors).max().item()}


if __name__ == "__main__":
    torch.manual_seed(42)
    result = check()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    assert result["max_abs"] == 0
