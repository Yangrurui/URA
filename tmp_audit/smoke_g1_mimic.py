import os, sys, time, pickle
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
sys.path.insert(0, "/root/differential_policies")
os.chdir("/root/differential_policies")

import jax
import jax.numpy as jp
from brax import envs
from brax.training.acme import running_statistics
from envs import register_g1_mimic  # noqa
from envs.g1_mimic_warp_jax import build_g1_mimic_mj_model
import shac.networks as shac_networks

t0 = time.perf_counter()
env = envs.get_environment(
    "g1_mimic_29dof",
    dataset_path="data/lafan34_g1_50hz.npz",
    action_scale=0.8,
    physics_steps_per_control_step=10,
    episode_length=500,
    backend="mjwarp",
    early_termination=True,
)
mj_m = build_g1_mimic_mj_model()
print(f"Loaded G1Mimic29DoF in {time.perf_counter()-t0:.2f}s | obs={env.observation_size} act={env.action_size} dt={env.dt} sim_dt={mj_m.opt.timestep} substeps=10 clips={env.num_clips}")
print(f"MJModel: nq={mj_m.nq} nv={mj_m.nv} nu={mj_m.nu} total_mass={mj_m.body_mass.sum():.2f}kg")
print("Actuator names (29):", [mj_m.actuator(i).name for i in range(mj_m.nu)])
print("Actuator kp:", [round(float(x), 1) for x in mj_m.actuator_gainprm[:, 0]])
print("Actuator forcerange max:", [round(float(x), 1) for x in mj_m.jnt_actfrcrange[1:, 1]])
print("Joint damping (act):", [round(float(x), 2) for x in mj_m.dof_damping[6:]])
print("Joint frictionloss (act):", [round(float(x), 2) for x in mj_m.dof_frictionloss[6:]])

with open("saved_policies/g1_mimic_lafan34_e4096_u4k", "rb") as f:
    policy_params = pickle.load(f)

obs_size = env.observation_size
nets = shac_networks.make_shac_networks(
    observation_size=obs_size,
    action_size=env.action_size,
    preprocess_observations_fn=running_statistics.normalize,
    policy_hidden_layer_sizes=(512, 256, 128),
    value_hidden_layer_sizes=(256, 256),
    scalar_var=False,
    layer_norm=True,
)
make_policy = shac_networks.make_inference_fn(nets)
policy = make_policy(policy_params, deterministic=True)

for B, steps in [(64, 200)]:
    key = jax.random.PRNGKey(0)
    keys = jax.random.split(key, B)
    reset_fn = jax.jit(jax.vmap(env.reset))
    step_fn = jax.jit(jax.vmap(env.step))
    act_fn = jax.jit(policy)

    state = reset_fn(keys)
    # warmup JIT
    for _ in range(5):
        a, _ = act_fn(state.obs, key)
        state = step_fn(state, a)
    jax.block_until_ready(state.obs)

    t_s = time.perf_counter()
    rew_sum = jp.zeros(B)
    mpjpe_sum = jp.zeros(B)
    qmae_sum = jp.zeros(B)
    done_any = jp.zeros(B)
    for _ in range(steps):
        a, _ = act_fn(state.obs, key)
        state = step_fn(state, a)
        rew_sum = rew_sum + state.reward
        mpjpe_sum = mpjpe_sum + state.metrics["mpjpe_m"]
        qmae_sum = qmae_sum + state.metrics["qpos_mae"]
        done_any = jp.maximum(done_any, state.done)
    jax.block_until_ready(rew_sum)
    dt = time.perf_counter() - t_s
    ms_step = dt * 1000.0 / steps
    sps = (B * steps) / dt
    print(f"[B={B:4d}] {steps} steps in {dt:.3f}s | {ms_step:.3f} ms/ctrl-step | {sps:,.0f} env-steps/s | mean_ret={float(rew_sum.mean()):.2f} | mean_mpjpe={float((mpjpe_sum/steps).mean()):.4f}m | qpos_mae={float((qmae_sum/steps).mean()):.4f}rad | fail_frac={float(done_any.mean()):.3f} | finite={bool(jp.isfinite(state.obs).all())}")
