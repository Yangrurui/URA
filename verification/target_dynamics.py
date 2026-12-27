"""Offline simulator audit only. The policy and buffer never receive the inspected fields."""
import json
import sys
from pathlib import Path

import torch

from scripts.run_step3_unseen_policy import UnseenTargetEnv


def physical_state(env):
    keys = ("body_mass", "body_ipos", "dof_frictionloss", "dof_damping", "geom_friction")
    return {k: getattr(env.sim.model, k).clone() for k in keys}


def check(nominal):
    env = UnseenTargetEnv("fourier_n1", num_envs=10, seed=42, nominal=nominal)
    try:
        original = physical_state(env)
        base = dict(body_mass=env._base_mass, body_ipos=env._base_ipos, dof_damping=env._base_damping,
                    dof_frictionloss=env._base_frictionloss, geom_friction=env._base_geom_friction)
        for _ in range(2):
            env.reset_all()
            assert all(torch.equal(original[k], value) for k, value in physical_state(env).items())
        changed = {k: (v - base[k]).abs().max().item() for k, v in original.items()}
        dispersion = {k: (v - v[:1]).abs().max().item() for k, v in original.items()}
        assert (max(changed.values()) == 0) == nominal
        assert (max(dispersion.values()) == 0) == nominal
        assert not env.xi_hidden.count_nonzero() and not env._joint_offset_native.count_nonzero()
        return dict(reset_drift=0, max_abs_from_nominal=changed, max_abs_from_first_lane=dispersion)
    finally:
        env.close()


if __name__ == "__main__":
    report = {"legacy": check(False), "nominal": check(True)}
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2) + "\n")
    print("N1 nominal and legacy reset contracts verified")
