import os, sys, time
sys.path.insert(0, "/root/PartyMimic/src")
import torch
from partymimic.adam_v2.adam_v2_constants import SPEC as robot
from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim, DECIMATION, PHYSICS_DT
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg, MAX_STEP_REWARD
from partymimic.motion import MotionLib, CONTROL_DT
from partymimic.networks import Policy, WorldModel, policy_kwargs

dev = "cuda:0"
ckpt_path = "/root/PartyMimic/logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt"
clips = [
    "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips/lafan1_extra__dance1_subject2.npz",
    "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips/lafan1_extra__dance2_subject2.npz",
    "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips/lafan1__jumps1_subject1__be0eb79fbef7__92-12223__clean_11042_11542.npz",
    "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips/lafan1__fight1_subject3__72c9a49472ce__120-12245__clean_7770_8770.npz",
]

t0 = time.perf_counter()
ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
a_ = ck["args"]
kin = Kinematics(robot, dev)
motion = MotionLib(clips, kin, dev, robot.load_motion, end_hold_frames=a_.get("end_hold_frames", 100))
K = a_["goal_frames"]
Hh = a_["hist"]
print(f"Loaded ckpt+motion in {time.perf_counter()-t0:.2f}s | CONTROL_DT={CONTROL_DT} ({1/CONTROL_DT:.0f}Hz) PHYSICS_DT={PHYSICS_DT} DECIMATION={DECIMATION}")
print(f"Robot: {robot.name} | J={robot.num_joints} | tracked_bodies={len(robot.tracked_bodies)}")

xi_layout = XiLayout(robot, dev)
print(f"xi_dim={xi_layout.dim}")
for k, v in xi_layout.slices.items():
    print(f"  xi[{k:16s}]: [{v.start:3d}:{v.stop:3d}] (dim={v.stop-v.start})")

mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), xi_layout.dim,
          sensing=robot.sensing, cfg=RewardCfg(contact_z=robot.contact_z), xi_slices=xi_layout.slices)
print(f"obs_dim={mdp.obs_dim} | goal_dim(K={K})={motion.goal_dim(K)} | critic_goal_dim(K=10)={motion.goal_dim(10)}")

enc_h = [int(x) for x in a_["enc_hidden"].split(",")]
dec_h = [int(x) for x in a_["dec_hidden"].split(",")]
pi = Policy(mdp.obs_dim, motion.goal_dim(K), robot.num_joints, hist=Hh,
            enc_hidden=enc_h, dec_hidden=dec_h, **policy_kwargs(a_, robot)).to(dev)
pi.load_state_dict(ck["pi"])
pi.eval()

wm_h = [int(x) for x in a_["wm_hidden"].split(",")]
wm = WorldModel(robot.num_joints, xi_layout.dim, hidden=wm_h, structured=a_.get("wm_structured", True), prev_action_steps=2).to(dev)
wm.load_state_dict(ck["wm"])
wm.eval()
print(f"Policy params: {sum(p.numel() for p in pi.parameters()):,} | WM params: {sum(p.numel() for p in wm.parameters()):,}")

for N, steps in [(1, 1000), (64, 200), (512, 200), (2048, 200)]:
    env = TrackingSim(make_sim(robot, njmax=a_.get("mjw_njmax", 384)), N, robot, motion, mdp, dev, eval_mode=True, randomize=False)
    ids = torch.arange(N, device=dev)
    clip_of = ids % len(clips)
    env.reset(ids, motion.clip_start[clip_of].clone())
    hist = None
    with torch.no_grad():
        for _ in range(10):
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist, motion.goal(env.f, K))
            out = env.step(a)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        ret_sum = torch.zeros(N, device=dev)
        for _ in range(steps):
            o = env.observe()
            hist = torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            a = pi(hist, motion.goal(env.f, K))
            out = env.step(a)
            ret_sum += out["r"]
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_start
    ms_per_step = dt * 1000.0 / steps
    env_sps = (N * steps) / dt
    norm_r = (ret_sum / (steps * MAX_STEP_REWARD)).mean().item()
    print(f"[N={N:4d}] {steps:4d} steps in {dt:.3f}s | {ms_per_step:.3f} ms/ctrl-step | {env_sps:,.0f} env-steps/s | norm_ret={norm_r:.4f} | finite={bool(torch.isfinite(a).all() and torch.isfinite(ret_sum).all())}")
    if N == 1:
        S0 = env.state()
        xi_n = xi_layout.normalize(env.xi)
        with torch.no_grad():
            S1_wm = wm.step(S0, a, env.a_prev, xi_n, env.a_prev)
            cf = mdp.critic_features(S0, env.f, xi_n)
        print(f"critic_features dim={cf.shape[-1]} (+ critic_goal_dim(10)={motion.goal_dim(10)} => total={cf.shape[-1] + motion.goal_dim(10)})")
        print(f"WM 1-step finite: {all(torch.isfinite(x).all() for x in S1_wm)} | p1_delta={(S1_wm[0]-S0[0]).norm().item():.4f}m")
        sim = env.sim
        print("sim.model fields:",
              "dof_frictionloss", tuple(sim.model.dof_frictionloss.shape),
              "dof_damping", tuple(sim.model.dof_damping.shape),
              "dof_armature", tuple(sim.model.dof_armature.shape),
              "body_mass", tuple(sim.model.body_mass.shape),
              "body_ipos", tuple(sim.model.body_ipos.shape),
              "body_inertia", tuple(sim.model.body_inertia.shape),
              "geom_friction", tuple(sim.model.geom_friction.shape),
              "geom_solref", tuple(sim.model.geom_solref.shape))
        act0 = env.robot.actuators[0]
        print("actuator[0]:", type(act0).__name__,
              "stiffness", tuple(act0.stiffness.shape),
              "damping", tuple(act0.damping.shape),
              "force_limit", tuple(act0.force_limit.shape))
        # Mutate torque limit, kp, kd, dof_frictionloss, body_mass, body_ipos in-place and step
        sim.model.dof_frictionloss[:, 6:] += 1.5
        sim.model.dof_damping[:, 6:] *= 1.5
        sim.model.body_mass[:, 1] *= 1.2
        sim.model.body_ipos[:, 1, 0] += 0.05
        act0.stiffness *= 0.7
        act0.damping *= 0.7
        act0.force_limit *= 0.65
        out_p = env.step(a)
        print("Perturbed step finite:", bool(torch.isfinite(out_p["r"]).all()), "r=", round(out_p["r"].item(), 5))
    del env
    torch.cuda.empty_cache()
