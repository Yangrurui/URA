"""Cross-embodiment & multi-dynamics MJLab/MJWarp pretraining environments for URA WAV.

Supports:
1. AdamV2PretrainEnv (25-DoF, 58.75 kg):
   - Uses PartyMimic TrackingSim + adam_v2_avatar_v1_velfix training clips
     (STRICTLY excluding all held-out evaluation clips defined in ura/bench/clips.py!)
   - Randomizes nominal physical specifications (kp, kd, torque, vel in [0.7, 1.3],
     armature in [0.5, 2.0], mass in [0.8, 1.2]) applied to simulator & encoded in kappa_r (+5% log-normal noise)
   - Independently randomizes unobservable hidden dynamics xi (8-D: static friction, dynamic/joint friction,
     torso CoM xyz shift, hand/torso payload, joint offset scale, residual damping) that NEVER enter kappa_r
2. UnitreeG1PretrainEnv (29-DoF, 33.34 kg):
   - Uses mjlab.asset_zoo.robots.unitree_g1 (exact XML matching ura/morphology.py & ura/fk.py)
     + /root/differential_policies/data/lafan34_g1_50hz.npz (34 LAFAN1 clips, 394,406 frames @ 50 Hz)
   - Same nominal-spec randomization into kappa_r + independent hidden dynamics xi
"""

from __future__ import annotations

import glob
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ura.fk import DifferentiableFK
from ura.interfaces import (
    CONTROL_DT,
    NUM_SLOTS,
    NUM_TRACKED_BODIES,
    WAVState,
    canonical_action_to_native,
    mat_to_6d,
    mat_to_quat,
    mm3,
    mv3,
    native_action_to_canonical,
    native_to_canonical,
    quat_to_mat,
    sample_ref_offsets,
    world_tuple_to_wav_state,
    yaw_mat,
)
from ura.morphology import RobotMorphology, build_morphology, sample_randomized_morphology

PARTYMIMIC_SRC = "/root/PartyMimic/src"
ADAM_CLIPS_ROOT = "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips"
G1_LAFAN34_NPZ = "/root/differential_policies/data/lafan34_g1_50hz.npz"

if PARTYMIMIC_SRC not in sys.path:
    sys.path.insert(0, PARTYMIMIC_SRC)


def get_excluded_eval_filenames() -> set[str]:
    """Return all clip basenames used in any evaluation suite to guarantee ZERO train/eval leakage."""
    from ura.bench.clips import HARD_DANCE_FULL_CLIPS, SUITES

    excluded: set[str] = set()
    for specs in SUITES.values():
        for sp in specs:
            fn = sp.filename if sp.filename.endswith(".npz") else f"{sp.filename}.npz"
            excluded.add(fn)
    for sp in HARD_DANCE_FULL_CLIPS:
        fn = sp.filename if sp.filename.endswith(".npz") else f"{sp.filename}.npz"
        excluded.add(fn)
    return excluded


def build_ref_window(
    ref_body_pos_w: torch.Tensor,
    ref_body_rot_w: torch.Tensor,
    ref_q_slot: torch.Tensor,
    offsets: torch.Tensor,
    robot_root_pos: torch.Tensor,
    robot_root_quat: torch.Tensor,
    length_scale: float | torch.Tensor,
    slot_mask: torch.Tensor,
    reference_forcing: str = "none",
) -> torch.Tensor:
    """Build the 6-frame (B, 6, 158) WAV reference window in the robot's heading frame."""
    B, K, Nb, _ = ref_body_pos_w.shape
    R_root = quat_to_mat(robot_root_quat)
    H = yaw_mat(R_root)
    Ht = H.transpose(-1, -2)[:, None, None, :, :]

    if not torch.is_tensor(length_scale):
        r = float(length_scale)
    else:
        r = length_scale.view(B, 1, 1, 1)

    if reference_forcing == "xy":
        anchor = torch.cat(
            (ref_body_pos_w[:, :1, :1, :2], torch.zeros_like(ref_body_pos_w[:, :1, :1, 2:3])), dim=-1
        )
        rel_p_w = ref_body_pos_w - anchor
        rel_p_w = rel_p_w - torch.cat(
            (torch.zeros_like(robot_root_pos[:, None, None, :2]), robot_root_pos[:, None, None, 2:3]),
            dim=-1,
        )
    elif reference_forcing == "xyz":
        rel_p_w = ref_body_pos_w - ref_body_pos_w[:, :1, :1, :]
    else:
        rel_p_w = ref_body_pos_w - robot_root_pos[:, None, None, :]

    p_h = mv3(Ht, rel_p_w) / r
    R_h = mm3(Ht, ref_body_rot_w)
    r6d = mat_to_6d(R_h)

    q_masked = ref_q_slot * slot_mask.to(ref_q_slot.device, ref_q_slot.dtype).view(1, 1, -1)
    dt_feat = (offsets.to(ref_q_slot.dtype) / 33.0).unsqueeze(-1)

    return torch.cat(
        (
            p_h.reshape(B, K, Nb * 3),
            r6d.reshape(B, K, Nb * 6),
            q_masked,
            dt_feat,
        ),
        dim=-1,
    )


def _apply_nominal_spec_scales_to_mjlab(
    sim_model,
    actuators,
    morph: RobotMorphology,
    scales: Dict[str, np.ndarray | float],
    base_mass: torch.Tensor,
    base_inertia: torch.Tensor,
    base_armature: torch.Tensor,
    base_stiffness: List[torch.Tensor],
    base_damping: List[torch.Tensor],
    base_force_limit: List[torch.Tensor],
    joint_name_to_act_slice: List[Tuple[int, np.ndarray]],
) -> None:
    """Apply nominal spec scales (kp, kd, torque, armature, mass) in-place onto MJWarp tensors."""
    dev = base_mass.device
    m_scale = float(scales["mass"])
    sim_model.body_mass[:, :] = base_mass * m_scale
    sim_model.body_inertia[:, :, :] = base_inertia * m_scale

    arm_slot = torch.tensor(scales["armature"], dtype=torch.float32, device=dev)
    nat_to_slot = torch.tensor(morph.native_to_slot, dtype=torch.long, device=dev)
    arm_nat = arm_slot[nat_to_slot]
    sim_model.dof_armature[:, 6 : 6 + morph.num_native_joints] = (
        base_armature[:, 6 : 6 + morph.num_native_joints] * arm_nat.unsqueeze(0)
    )

    kp_slot = torch.tensor(scales["kp"], dtype=torch.float32, device=dev)
    kd_slot = torch.tensor(scales["kd"], dtype=torch.float32, device=dev)
    tq_slot = torch.tensor(scales["torque"], dtype=torch.float32, device=dev)
    kp_nat = kp_slot[nat_to_slot]
    kd_nat = kd_slot[nat_to_slot]
    tq_nat = tq_slot[nat_to_slot]

    for act_idx, nat_ids in joint_name_to_act_slice:
        act = actuators[act_idx]
        idx_t = torch.tensor(nat_ids, dtype=torch.long, device=dev)
        for attr, base_t, scale_v in (
            ("stiffness", base_stiffness[act_idx], kp_nat[idx_t]),
            ("damping", base_damping[act_idx], kd_nat[idx_t]),
            ("force_limit", base_force_limit[act_idx], tq_nat[idx_t]),
        ):
            cur = getattr(act, attr, None)
            if cur is not None and base_t.numel() > 0:
                if base_t.ndim == 2:
                    cur.copy_(base_t * scale_v.unsqueeze(0))
                elif base_t.ndim == 1:
                    cur.copy_(base_t * scale_v)
                else:
                    cur.copy_(base_t * scale_v.mean())


class AdamV2PretrainEnv:
    """Batched Adam V2 pretraining environment with nominal-spec clusters (kappa_r) + hidden xi."""

    def __init__(
        self,
        num_envs: int = 512,
        device: str = "cuda:0",
        max_clips: int = 400,
        randomize_nominal_spec: bool = True,
        log_normal_noise_std: float = 0.05,
        seed: int = 0,
    ):
        from partymimic.adam_v2.adam_v2_constants import SPEC as robot
        from partymimic.dr import XiLayout
        from partymimic.env import DECIMATION, PHYSICS_DT, TrackingSim, make_sim
        from partymimic.kinematics import Kinematics
        from partymimic.mdp import MDP, RewardCfg
        from partymimic.motion import MotionLib

        self.robot_name = "adam_v2"
        self.num_envs = int(num_envs)
        self.device = device
        self.randomize_nominal_spec = randomize_nominal_spec
        self.log_normal_noise_std = log_normal_noise_std
        self.rng = np.random.default_rng(seed)
        self.torch_rng = torch.Generator(device=device)
        self.torch_rng.manual_seed(seed)

        excluded = get_excluded_eval_filenames()
        all_files = sorted(glob.glob(os.path.join(ADAM_CLIPS_ROOT, "*.npz")))
        train_files = [f for f in all_files if os.path.basename(f) not in excluded]
        if max_clips > 0 and len(train_files) > max_clips:
            idx = self.rng.choice(len(train_files), size=max_clips, replace=False)
            train_files = [train_files[i] for i in sorted(idx)]
        self.clip_files = train_files

        self.kin = Kinematics(robot, device)
        self.motion = MotionLib(self.clip_files, self.kin, device, robot.load_motion, end_hold_frames=0)
        self.xi_layout = XiLayout(robot, device)
        self.mdp = MDP(
            self.kin,
            self.motion,
            torch.tensor(robot.default_joint_pos_list(), device=device),
            self.xi_layout.dim,
            sensing=robot.sensing,
            cfg=RewardCfg(contact_z=robot.contact_z),
            xi_slices=self.xi_layout.slices,
        )
        self.sim_env = TrackingSim(
            make_sim(robot, njmax=384),
            self.num_envs,
            robot,
            self.motion,
            self.mdp,
            device,
            eval_mode=False,
            randomize=False,
        )
        self._decimation = DECIMATION
        self._physics_dt = PHYSICS_DT

        self.nominal_morph = build_morphology("adam_v2", device=device)
        self.morph = self.nominal_morph
        self.fk = DifferentiableFK(self.nominal_morph, device=device)

        self.sim_env.sim.expand_model_fields(("body_inertia", "body_ipos", "body_mass", "dof_armature", "dof_damping", "dof_frictionloss", "geom_friction"))
        m = self.sim_env.sim.model
        self._base_mass = m.body_mass.clone()
        self._base_inertia = m.body_inertia.clone()
        self._base_ipos = m.body_ipos.clone()
        self._base_armature = m.dof_armature.clone()
        self._base_damping = m.dof_damping.clone()
        self._base_frictionloss = m.dof_frictionloss.clone()
        self._base_geom_friction = m.geom_friction.clone()

        self._act_slices: List[Tuple[int, np.ndarray]] = []
        self._base_act_kp: List[torch.Tensor] = []
        self._base_act_kd: List[torch.Tensor] = []
        self._base_act_fl: List[torch.Tensor] = []
        for ai, act in enumerate(self.sim_env.robot.actuators):
            tids = act.target_ids
            j_ids = np.array(tids.cpu().tolist() if torch.is_tensor(tids) else list(tids), dtype=np.int64)
            self._act_slices.append((ai, j_ids))
            self._base_act_kp.append(act.stiffness.clone() if getattr(act, "stiffness", None) is not None else torch.empty(0, device=device))
            self._base_act_kd.append(act.damping.clone() if getattr(act, "damping", None) is not None else torch.empty(0, device=device))
            self._base_act_fl.append(act.force_limit.clone() if getattr(act, "force_limit", None) is not None else torch.empty(0, device=device))

        ent = self.sim_env.robot
        body_names = list(ent.body_names)
        self._torso_bid = int(ent.indexing.body_ids[body_names.index("waistYaw_link")].item())
        self._lhand_bid = int(ent.indexing.body_ids[body_names.index("wristYaw_left_link")].item())
        self._rhand_bid = int(ent.indexing.body_ids[body_names.index("wristYaw_right_link")].item())

        self._ref_q_slot = native_to_canonical(self.motion.q, self.morph.native_to_slot)
        self._ref_qd_slot = native_to_canonical(self.motion.qd, self.morph.native_to_slot)
        self._ref_body_quat = mat_to_quat(self.motion.body_R)

        self.xi_hidden = torch.zeros(self.num_envs, 8, device=device)
        self._joint_offset_native = torch.zeros(self.num_envs, self.morph.num_native_joints, device=device)
        self.a_prev_slot = torch.zeros(self.num_envs, NUM_SLOTS, device=device)
        self.pm_obs_hist = torch.zeros(self.num_envs, 10, 87, device=device)

        self.resample_nominal_spec()
        self.reset_all()

    def resample_nominal_spec(self) -> RobotMorphology:
        if self.randomize_nominal_spec:
            morph, scales = sample_randomized_morphology(
                "adam_v2",
                device=self.device,
                log_normal_noise_std=self.log_normal_noise_std,
                rng=self.rng,
            )
            self.morph = morph
            _apply_nominal_spec_scales_to_mjlab(
                self.sim_env.sim.model,
                self.sim_env.robot.actuators,
                self.morph,
                scales,
                self._base_mass,
                self._base_inertia,
                self._base_armature,
                self._base_act_kp,
                self._base_act_kd,
                self._base_act_fl,
                self._act_slices,
            )
            self._nom_mass = self.sim_env.sim.model.body_mass.clone()
        else:
            self.morph = self.nominal_morph
            self._nom_mass = self._base_mass.clone()
        return self.morph

    def _randomize_hidden_xi(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        dev = self.device
        r_len = self.morph.length_scale
        m_ratio = self.morph.mass / 33.341142

        mu_static = torch.empty(n, device=dev).uniform_(0.3, 1.6, generator=self.torch_rng)
        mu_dyn = torch.empty(n, device=dev).uniform_(0.3, 1.2, generator=self.torch_rng)
        com_x = torch.empty(n, device=dev).uniform_(-0.025 * r_len, 0.025 * r_len, generator=self.torch_rng)
        com_y = torch.empty(n, device=dev).uniform_(-0.05 * r_len, 0.05 * r_len, generator=self.torch_rng)
        com_z = torch.empty(n, device=dev).uniform_(-0.05 * r_len, 0.05 * r_len, generator=self.torch_rng)
        hand_payload = torch.empty(n, device=dev).uniform_(0.0, 1.0 * m_ratio, generator=self.torch_rng)
        j_off = torch.empty(n, self.morph.num_native_joints, device=dev).uniform_(-0.01, 0.01, generator=self.torch_rng)
        damp_mult = torch.empty(n, device=dev).uniform_(0.7, 1.5, generator=self.torch_rng)

        self._joint_offset_native[env_ids] = j_off

        m = self.sim_env.sim.model
        m.geom_friction[env_ids, :, 0] = self._base_geom_friction[env_ids, :, 0] * mu_static.unsqueeze(-1)
        m.dof_frictionloss[env_ids, 6:] = self._base_frictionloss[env_ids, 6:] * mu_dyn.unsqueeze(-1)
        m.dof_damping[env_ids, 6:] = self._base_damping[env_ids, 6:] * damp_mult.unsqueeze(-1)
        m.body_ipos[env_ids, self._torso_bid, 0] = self._base_ipos[env_ids, self._torso_bid, 0] + com_x
        m.body_ipos[env_ids, self._torso_bid, 1] = self._base_ipos[env_ids, self._torso_bid, 1] + com_y
        m.body_ipos[env_ids, self._torso_bid, 2] = self._base_ipos[env_ids, self._torso_bid, 2] + com_z
        m.body_mass[env_ids, self._lhand_bid] = self._nom_mass[env_ids, self._lhand_bid] + 0.5 * hand_payload
        m.body_mass[env_ids, self._rhand_bid] = self._nom_mass[env_ids, self._rhand_bid] + 0.5 * hand_payload

        self.xi_hidden[env_ids] = torch.stack(
            (
                (mu_static - 0.95) / 0.4,
                (mu_dyn - 0.75) / 0.3,
                com_x / (0.025 * r_len),
                com_y / (0.05 * r_len),
                com_z / (0.05 * r_len),
                hand_payload / max(1.0 * m_ratio, 1e-3),
                j_off.mean(dim=-1) / 0.01,
                (damp_mult - 1.1) / 0.3,
            ),
            dim=-1,
        )

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        if n == 0:
            return
        self._randomize_hidden_xi(env_ids)
        clip_ids = torch.randint(0, len(self.clip_files), (n,), device=self.device, generator=self.torch_rng)
        c_start = self.motion.clip_start[clip_ids]
        c_len = self.motion.clip_len[clip_ids]
        max_off = (c_len - 64).clamp(min=1)
        rand_u = torch.rand(n, device=self.device, generator=self.torch_rng)
        frames = c_start + (rand_u * max_off.float()).long()
        self.sim_env.reset(env_ids, frames)
        self.a_prev_slot[env_ids] = 0.0
        o_pm = self.sim_env.observe()
        self.pm_obs_hist[env_ids] = o_pm[env_ids].unsqueeze(1).expand(-1, 10, -1)

    def reset_all(self) -> None:
        self.reset_envs(torch.arange(self.num_envs, device=self.device))

    @property
    def f(self) -> torch.Tensor:
        return self.sim_env.f

    @property
    def clip_id_of_frame(self) -> torch.Tensor:
        return self.motion.clip_id

    @property
    def clip_end(self) -> torch.Tensor:
        return self.motion.clip_end

    def get_wav_state(self) -> WAVState:
        S = self.sim_env.state()
        return world_tuple_to_wav_state(S[0], S[1], S[2], S[3], S[4], S[5], self.morph.native_to_slot)

    def get_pm_obs_and_goal(self) -> Tuple[torch.Tensor, torch.Tensor]:
        o_pm = self.sim_env.observe()
        self.pm_obs_hist = torch.cat((self.pm_obs_hist[:, 1:], o_pm.unsqueeze(1)), dim=1)
        goal_pm = self.motion.goal(self.sim_env.f, 1)
        return self.pm_obs_hist, goal_pm

    def get_ref_window(self, f: torch.Tensor, state: WAVState, deterministic: bool = False) -> torch.Tensor:
        B = f.shape[0]
        offsets = sample_ref_offsets(B, self.device, deterministic=deterministic)
        c_end = self.motion.clip_end[self.motion.clip_id[f]]
        fut = torch.minimum(f.unsqueeze(-1) + offsets, c_end.unsqueeze(-1))
        return build_ref_window(
            self.motion.body_p[fut],
            self.motion.body_R[fut],
            self._ref_q_slot[fut],
            offsets,
            state.root_pos,
            state.root_quat,
            self.morph.length_scale,
            self.morph.slot_mask,
        )

    def get_ref_step_targets(self, f: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        f_clamped = f.clamp(0, self.motion.num_frames - 1)
        return (
            self.motion.body_p[f_clamped],
            self._ref_body_quat[f_clamped],
            self.motion.body_v[f_clamped],
            self.motion.body_w[f_clamped],
        )

    def step_canonical(self, a_canon: torch.Tensor) -> Dict[str, torch.Tensor]:
        a_masked = a_canon * self.morph.slot_mask.unsqueeze(0)
        a_rad_nat = canonical_action_to_native(
            a_masked, torch.ones_like(self.morph.action_scale_native), self.morph.native_to_slot
        )
        a_pm = (a_rad_nat + self._joint_offset_native) / self.morph.action_scale_native.clamp(min=1e-8)
        out = self.sim_env.step(a_pm)
        self.a_prev_slot = a_masked.detach()
        done = out["done"]
        return {
            "state": self.get_wav_state(),
            "done": done,
            "term": out["term"],
            "f": self.sim_env.f.clone(),
            "clip_id": self.motion.clip_id[self.sim_env.f.clamp(max=self.motion.num_frames - 1)],
            "xi": self.xi_hidden.clone(),
        }


class UnitreeG1PretrainEnv:
    """Batched Unitree G1 (29-DoF) MJLab/MJWarp pretraining environment on LAFAN34 (50 Hz)."""

    def __init__(
        self,
        num_envs: int = 256,
        device: str = "cuda:0",
        randomize_nominal_spec: bool = True,
        log_normal_noise_std: float = 0.05,
        seed: int = 100,
    ):
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        from mjlab.terrains import TerrainEntityCfg

        self.robot_name = "unitree_g1"
        self.num_envs = int(num_envs)
        self.device = device
        self.randomize_nominal_spec = randomize_nominal_spec
        self.log_normal_noise_std = log_normal_noise_std
        self.rng = np.random.default_rng(seed)
        self.torch_rng = torch.Generator(device=device)
        self.torch_rng.manual_seed(seed)

        self.nominal_morph = build_morphology("unitree_g1", device=device)
        self.morph = self.nominal_morph
        self.fk = DifferentiableFK(self.nominal_morph, device=device)

        self._decimation = 4
        self._physics_dt = CONTROL_DT / self._decimation
        scene_cfg = SceneCfg(
            num_envs=self.num_envs,
            env_spacing=0.0,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": get_g1_robot_cfg()},
        )
        sim_cfg = SimulationCfg(
            njmax=384,
            nconmax=128,
            mujoco=MujocoCfg(
                timestep=self._physics_dt,
                integrator="implicitfast",
                cone="pyramidal",
                solver="newton",
                iterations=50,
                ls_iterations=25,
                tolerance=1e-5,
            ),
        )
        self.scene = Scene(scene_cfg, device=device)
        mj_model = self.scene.compile()
        # MuJoCo-Warp MULTICCD rejects non-zero geom/pair margins; clear margins/gaps cleanly
        mj_model.geom_margin[:] = 0.0
        mj_model.geom_gap[:] = 0.0
        if mj_model.npair > 0:
            mj_model.pair_margin[:] = 0.0
            mj_model.pair_gap[:] = 0.0
        self.sim = Simulation(num_envs=self.num_envs, cfg=sim_cfg, model=mj_model, device=device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.robot = self.scene["robot"]

        d = np.load(G1_LAFAN34_NPZ, allow_pickle=True)
        qpos = torch.tensor(d["qpos"], dtype=torch.float32, device=device)
        qvel = torch.tensor(d["qvel"], dtype=torch.float32, device=device)
        self.clip_start = torch.tensor(d["clip_starts"], dtype=torch.long, device=device)
        self.clip_end = torch.tensor(d["clip_ends"], dtype=torch.long, device=device) - 1
        self.clip_len = self.clip_end - self.clip_start + 1
        self.num_clips = int(self.clip_start.shape[0])
        self.num_frames = int(qpos.shape[0])

        clip_ids = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for ci in range(self.num_clips):
            clip_ids[self.clip_start[ci] : self.clip_end[ci] + 1] = ci
        self.clip_id_of_frame = clip_ids

        self.ref_root_p = qpos[:, 0:3]
        self.ref_root_quat = qpos[:, 3:7]
        self.ref_root_R = quat_to_mat(self.ref_root_quat)
        self.ref_q_native = qpos[:, 7:36]
        self.ref_root_v_w = qvel[:, 0:3]
        self.ref_root_w_w = qvel[:, 3:6]
        self.ref_qd_native = qvel[:, 6:35]
        self._ref_q_slot = native_to_canonical(self.ref_q_native, self.morph.native_to_slot)
        self._ref_qd_slot = native_to_canonical(self.ref_qd_native, self.morph.native_to_slot)

        with torch.no_grad():
            bps, bqs, bRs, bvs, bws = [], [], [], [], []
            for s in range(0, self.num_frames, 32768):
                e = min(s + 32768, self.num_frames)
                bp, bq, bR, bv, bw = self.fk.forward_with_vel(
                    self.ref_root_p[s:e],
                    self.ref_root_quat[s:e],
                    self.ref_root_v_w[s:e],
                    self.ref_root_w_w[s:e],
                    self._ref_q_slot[s:e],
                    self._ref_qd_slot[s:e],
                )
                bps.append(bp); bqs.append(bq); bRs.append(bR); bvs.append(bv); bws.append(bw)
            self.ref_body_p = torch.cat(bps, dim=0)
            self.ref_body_quat = torch.cat(bqs, dim=0)
            self.ref_body_R = torch.cat(bRs, dim=0)
            self.ref_body_v = torch.cat(bvs, dim=0)
            self.ref_body_w = torch.cat(bws, dim=0)

        self.sim.expand_model_fields(("body_inertia", "body_ipos", "body_mass", "dof_armature", "dof_damping", "dof_frictionloss", "geom_friction"))
        m = self.sim.model
        self._base_mass = m.body_mass.clone()
        self._base_inertia = m.body_inertia.clone()
        self._base_ipos = m.body_ipos.clone()
        self._base_armature = m.dof_armature.clone()
        self._base_damping = m.dof_damping.clone()
        self._base_frictionloss = m.dof_frictionloss.clone()
        self._base_geom_friction = m.geom_friction.clone()

        self._act_slices: List[Tuple[int, np.ndarray]] = []
        self._base_act_kp: List[torch.Tensor] = []
        self._base_act_kd: List[torch.Tensor] = []
        self._base_act_fl: List[torch.Tensor] = []
        for ai, act in enumerate(self.robot.actuators):
            tids = act.target_ids
            j_ids = np.array(tids.cpu().tolist() if torch.is_tensor(tids) else list(tids), dtype=np.int64)
            self._act_slices.append((ai, j_ids))
            self._base_act_kp.append(act.stiffness.clone() if getattr(act, "stiffness", None) is not None else torch.empty(0, device=device))
            self._base_act_kd.append(act.damping.clone() if getattr(act, "damping", None) is not None else torch.empty(0, device=device))
            self._base_act_fl.append(act.force_limit.clone() if getattr(act, "force_limit", None) is not None else torch.empty(0, device=device))

        bnames = list(self.robot.body_names)
        self._torso_bid = int(self.robot.indexing.body_ids[bnames.index("torso_link")].item())
        self._lhand_bid = int(self.robot.indexing.body_ids[bnames.index("left_wrist_yaw_link")].item())
        self._rhand_bid = int(self.robot.indexing.body_ids[bnames.index("right_wrist_yaw_link")].item())

        self.xi_hidden = torch.zeros(self.num_envs, 8, device=device)
        self._joint_offset_native = torch.zeros(self.num_envs, self.morph.num_native_joints, device=device)
        self.a_prev_slot = torch.zeros(self.num_envs, NUM_SLOTS, device=device)
        self.f = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.ep_step = torch.zeros(self.num_envs, dtype=torch.long, device=device)

        self.resample_nominal_spec()
        self.reset_all()

    def resample_nominal_spec(self) -> RobotMorphology:
        if self.randomize_nominal_spec:
            morph, scales = sample_randomized_morphology(
                "unitree_g1",
                device=self.device,
                log_normal_noise_std=self.log_normal_noise_std,
                rng=self.rng,
            )
            self.morph = morph
            _apply_nominal_spec_scales_to_mjlab(
                self.sim.model,
                self.robot.actuators,
                self.morph,
                scales,
                self._base_mass,
                self._base_inertia,
                self._base_armature,
                self._base_act_kp,
                self._base_act_kd,
                self._base_act_fl,
                self._act_slices,
            )
            self._nom_mass = self.sim.model.body_mass.clone()
        else:
            self.morph = self.nominal_morph
            self._nom_mass = self._base_mass.clone()
        return self.morph

    def _randomize_hidden_xi(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        dev = self.device
        r_len = self.morph.length_scale
        m_ratio = self.morph.mass / 33.341142

        mu_static = torch.empty(n, device=dev).uniform_(0.3, 1.6, generator=self.torch_rng)
        mu_dyn = torch.empty(n, device=dev).uniform_(0.3, 1.2, generator=self.torch_rng)
        com_x = torch.empty(n, device=dev).uniform_(-0.025 * r_len, 0.025 * r_len, generator=self.torch_rng)
        com_y = torch.empty(n, device=dev).uniform_(-0.05 * r_len, 0.05 * r_len, generator=self.torch_rng)
        com_z = torch.empty(n, device=dev).uniform_(-0.05 * r_len, 0.05 * r_len, generator=self.torch_rng)
        hand_payload = torch.empty(n, device=dev).uniform_(0.0, 1.0 * m_ratio, generator=self.torch_rng)
        j_off = torch.empty(n, self.morph.num_native_joints, device=dev).uniform_(-0.01, 0.01, generator=self.torch_rng)
        damp_mult = torch.empty(n, device=dev).uniform_(0.7, 1.5, generator=self.torch_rng)

        self._joint_offset_native[env_ids] = j_off
        m = self.sim.model
        m.geom_friction[env_ids, :, 0] = self._base_geom_friction[env_ids, :, 0] * mu_static.unsqueeze(-1)
        m.dof_frictionloss[env_ids, 6:] = self._base_frictionloss[env_ids, 6:] * mu_dyn.unsqueeze(-1)
        m.dof_damping[env_ids, 6:] = self._base_damping[env_ids, 6:] * damp_mult.unsqueeze(-1)
        m.body_ipos[env_ids, self._torso_bid, 0] = self._base_ipos[env_ids, self._torso_bid, 0] + com_x
        m.body_ipos[env_ids, self._torso_bid, 1] = self._base_ipos[env_ids, self._torso_bid, 1] + com_y
        m.body_ipos[env_ids, self._torso_bid, 2] = self._base_ipos[env_ids, self._torso_bid, 2] + com_z
        m.body_mass[env_ids, self._lhand_bid] = self._nom_mass[env_ids, self._lhand_bid] + 0.5 * hand_payload
        m.body_mass[env_ids, self._rhand_bid] = self._nom_mass[env_ids, self._rhand_bid] + 0.5 * hand_payload

        self.xi_hidden[env_ids] = torch.stack(
            (
                (mu_static - 0.95) / 0.4,
                (mu_dyn - 0.75) / 0.3,
                com_x / (0.025 * r_len),
                com_y / (0.05 * r_len),
                com_z / (0.05 * r_len),
                hand_payload / max(1.0 * m_ratio, 1e-3),
                j_off.mean(dim=-1) / 0.01,
                (damp_mult - 1.1) / 0.3,
            ),
            dim=-1,
        )

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        if n == 0:
            return
        self._randomize_hidden_xi(env_ids)
        clip_ids = torch.randint(0, self.num_clips, (n,), device=self.device, generator=self.torch_rng)
        c_start = self.clip_start[clip_ids]
        c_len = self.clip_len[clip_ids]
        max_off = (c_len - 64).clamp(min=1)
        rand_u = torch.rand(n, device=self.device, generator=self.torch_rng)
        frames = c_start + (rand_u * max_off.float()).long()
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev_slot[env_ids] = 0.0

        self.sim.reset(env_ids)
        root_pose = torch.cat((self.ref_root_p[frames], self.ref_root_quat[frames]), dim=-1)
        root_vel = torch.cat((self.ref_root_v_w[frames], self.ref_root_w_w[frames]), dim=-1)
        self.robot.write_root_state_to_sim(torch.cat((root_pose, root_vel), dim=-1), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(
            self.ref_q_native[frames], self.ref_qd_native[frames], env_ids=env_ids
        )
        self.sim.forward()
        self.scene.update(0.0)

    def reset_all(self) -> None:
        self.reset_envs(torch.arange(self.num_envs, device=self.device))

    def get_wav_state(self) -> WAVState:
        d = self.robot.data
        return world_tuple_to_wav_state(
            d.root_link_pos_w,
            d.root_link_quat_w,
            d.root_link_lin_vel_w,
            d.root_link_ang_vel_w,
            d.joint_pos,
            d.joint_vel,
            self.morph.native_to_slot,
        )

    def get_pd_ref_action_canonical(self, noise_std: float = 0.05) -> torch.Tensor:
        c_end = self.clip_end[self.clip_id_of_frame[self.f]]
        f1 = torch.minimum(self.f + 1, c_end)
        a_canon = (self._ref_q_slot[f1] - self.morph.default_q_slot.unsqueeze(0)) * self.morph.slot_mask.unsqueeze(0)
        if noise_std > 0.0:
            a_canon = a_canon + torch.randn_like(a_canon) * noise_std * self.morph.slot_mask.unsqueeze(0)
        return a_canon

    def get_ref_window(self, f: torch.Tensor, state: WAVState, deterministic: bool = False) -> torch.Tensor:
        B = f.shape[0]
        offsets = sample_ref_offsets(B, self.device, deterministic=deterministic)
        c_end = self.clip_end[self.clip_id_of_frame[f]]
        fut = torch.minimum(f.unsqueeze(-1) + offsets, c_end.unsqueeze(-1))
        return build_ref_window(
            self.ref_body_p[fut],
            self.ref_body_R[fut],
            self._ref_q_slot[fut],
            offsets,
            state.root_pos,
            state.root_quat,
            self.morph.length_scale,
            self.morph.slot_mask,
        )

    def get_ref_step_targets(self, f: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        f_clamped = f.clamp(0, self.num_frames - 1)
        return (
            self.ref_body_p[f_clamped],
            self.ref_body_quat[f_clamped],
            self.ref_body_v[f_clamped],
            self.ref_body_w[f_clamped],
        )

    def step_canonical(self, a_canon: torch.Tensor) -> Dict[str, torch.Tensor]:
        a_masked = a_canon * self.morph.slot_mask.unsqueeze(0)
        a_rad_nat = canonical_action_to_native(
            a_masked, torch.ones_like(self.morph.action_scale_native), self.morph.native_to_slot
        )
        q_target = self.morph.default_q_native.unsqueeze(0) + a_rad_nat + self._joint_offset_native
        for _ in range(self._decimation):
            self.robot.set_joint_position_target(q_target)
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(self._physics_dt)

        self.a_prev_slot = a_masked.detach()
        c_end = self.clip_end[self.clip_id_of_frame[self.f]]
        f1 = torch.minimum(self.f + 1, c_end)
        self.f = f1
        self.ep_step += 1

        st = self.get_wav_state()
        ref_z = self.ref_root_p[f1, 2]
        bad = ~(torch.isfinite(st.q).all(-1) & torch.isfinite(st.root_pos).all(-1)) | (st.root_pos.abs() > 1e3).any(-1)
        fell = ((st.root_pos[:, 2] - ref_z).abs() > 0.45) | (st.projected_gravity()[:, 2] > -0.2) | bad
        done = fell | (f1 >= c_end) | (self.ep_step >= 500)
        return {
            "state": st,
            "done": done,
            "term": fell,
            "f": f1.clone(),
            "clip_id": self.clip_id_of_frame[f1],
            "xi": self.xi_hidden.clone(),
        }


class ZooRobotPretrainEnv:
    """Generic MJLab/MJWarp pretraining environment for ANY of the 66 URA Robot Zoo humanoids.

    Uses ura.zoo.build_mjlab_entity_cfg, sample_randomized_zoo_morphology, build_zoo_fk,
    and load_and_retarget_lafan34 (50 Hz) with identical nominal-spec + hidden-xi protocol.
    """

    def __init__(
        self,
        robot_id: str,
        num_envs: int = 256,
        device: str = "cuda:0",
        max_lafan_clips: int = 16,
        randomize_nominal_spec: bool = True,
        log_normal_noise_std: float = 0.05,
        seed: int = 200,
    ):
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        from mjlab.terrains import TerrainEntityCfg
        from ura.zoo import (
            build_mjlab_entity_cfg,
            build_zoo_fk,
            build_zoo_morphology,
            get_robot_entry,
            load_and_retarget_lafan34,
            sample_randomized_zoo_morphology,
        )

        self.robot_name = robot_id
        self.num_envs = int(num_envs)
        self.device = device
        self.randomize_nominal_spec = randomize_nominal_spec
        self.log_normal_noise_std = log_normal_noise_std
        self.rng = np.random.default_rng(seed)
        self.torch_rng = torch.Generator(device=device)
        self.torch_rng.manual_seed(seed)

        self.entry = get_robot_entry(robot_id)
        self.nominal_morph = build_zoo_morphology(robot_id, device=device)
        self.morph = self.nominal_morph
        self.fk = build_zoo_fk(robot_id, device=device)
        self._sample_fn = sample_randomized_zoo_morphology

        self._decimation = 4
        self._physics_dt = CONTROL_DT / self._decimation
        scene_cfg = SceneCfg(
            num_envs=self.num_envs,
            env_spacing=0.0,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": build_mjlab_entity_cfg(robot_id)},
        )
        sim_cfg = SimulationCfg(
            njmax=384,
            nconmax=128,
            mujoco=MujocoCfg(
                timestep=self._physics_dt,
                integrator="implicitfast",
                cone="pyramidal",
                solver="newton",
                iterations=50,
                ls_iterations=25,
                tolerance=1e-5,
            ),
        )
        self.scene = Scene(scene_cfg, device=device)
        mj_model = self.scene.compile()
        # MuJoCo-Warp MULTICCD rejects non-zero geom/pair margins; clear margins/gaps cleanly
        mj_model.geom_margin[:] = 0.0
        mj_model.geom_gap[:] = 0.0
        if mj_model.npair > 0:
            mj_model.pair_margin[:] = 0.0
            mj_model.pair_gap[:] = 0.0
        self.sim = Simulation(num_envs=self.num_envs, cfg=sim_cfg, model=mj_model, device=device)
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.robot = self.scene["robot"]

        # Load & retarget 50 Hz LAFAN34 clips onto this zoo robot
        ret = load_and_retarget_lafan34(
            robot_id, max_clips=max_lafan_clips, device=device, compute_fk=True
        )
        self.clip_start = ret.clip_starts.to(device=device, dtype=torch.long)
        self.clip_end = ret.clip_ends.to(device=device, dtype=torch.long)
        self.clip_len = self.clip_end - self.clip_start + 1
        self.num_clips = int(self.clip_start.shape[0])
        self.num_frames = int(ret.root_pos.shape[0])

        clip_ids = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for ci in range(self.num_clips):
            clip_ids[self.clip_start[ci] : self.clip_end[ci] + 1] = ci
        self.clip_id_of_frame = clip_ids

        self.ref_root_p = ret.root_pos
        self.ref_root_quat = ret.root_quat
        self.ref_root_v_w = ret.root_lin_vel_w
        self.ref_root_w_w = ret.root_ang_vel_w
        self.ref_q_native = ret.q_native
        self.ref_qd_native = ret.qd_native
        self._ref_q_slot = ret.q_slot
        self._ref_qd_slot = ret.qd_slot
        self.ref_body_p = ret.body_pos_w
        self.ref_body_quat = ret.body_quat_w
        self.ref_body_R = ret.body_rot_w
        self.ref_body_v = ret.body_lin_vel_w
        self.ref_body_w = ret.body_ang_vel_w

        # Expand model fields for independent per-env physics
        self.sim.expand_model_fields(
            ("body_inertia", "body_ipos", "body_mass", "dof_armature", "dof_damping", "dof_frictionloss", "geom_friction")
        )
        m = self.sim.model
        self._base_mass = m.body_mass.clone()
        self._base_inertia = m.body_inertia.clone()
        self._base_ipos = m.body_ipos.clone()
        self._base_armature = m.dof_armature.clone()
        self._base_damping = m.dof_damping.clone()
        self._base_frictionloss = m.dof_frictionloss.clone()
        self._base_geom_friction = m.geom_friction.clone()

        self._act_slices: List[Tuple[int, np.ndarray]] = []
        self._base_act_kp: List[torch.Tensor] = []
        self._base_act_kd: List[torch.Tensor] = []
        self._base_act_fl: List[torch.Tensor] = []
        for ai, act in enumerate(self.robot.actuators):
            tids = act.target_ids
            j_ids = np.array(tids.cpu().tolist() if torch.is_tensor(tids) else list(tids), dtype=np.int64)
            self._act_slices.append((ai, j_ids))
            self._base_act_kp.append(act.stiffness.clone() if getattr(act, "stiffness", None) is not None else torch.empty(0, device=device))
            self._base_act_kd.append(act.damping.clone() if getattr(act, "damping", None) is not None else torch.empty(0, device=device))
            self._base_act_fl.append(act.force_limit.clone() if getattr(act, "force_limit", None) is not None else torch.empty(0, device=device))

        bnames = list(self.robot.body_names)
        def _bid(name: str, fallback: int) -> int:
            if name in bnames:
                return int(self.robot.indexing.body_ids[bnames.index(name)].item())
            return fallback

        root_bid = int(self.robot.indexing.body_ids[0].item())
        self._torso_bid = _bid(self.entry.tracked_bodies[1], root_bid)
        self._lhand_bid = _bid(self.entry.tracked_bodies[6], self._torso_bid)
        self._rhand_bid = _bid(self.entry.tracked_bodies[7], self._torso_bid)

        self.xi_hidden = torch.zeros(self.num_envs, 8, device=device)
        self._joint_offset_native = torch.zeros(self.num_envs, self.morph.num_native_joints, device=device)
        self.a_prev_slot = torch.zeros(self.num_envs, NUM_SLOTS, device=device)
        self.f = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.ep_step = torch.zeros(self.num_envs, dtype=torch.long, device=device)

        self.resample_nominal_spec()
        self.reset_all()

    def resample_nominal_spec(self) -> RobotMorphology:
        if self.randomize_nominal_spec:
            morph, scales = self._sample_fn(
                self.robot_name,
                device=self.device,
                log_normal_noise_std=self.log_normal_noise_std,
                rng=self.rng,
            )
            self.morph = morph
            _apply_nominal_spec_scales_to_mjlab(
                self.sim.model,
                self.robot.actuators,
                self.morph,
                scales,
                self._base_mass,
                self._base_inertia,
                self._base_armature,
                self._base_act_kp,
                self._base_act_kd,
                self._base_act_fl,
                self._act_slices,
            )
            self._nom_mass = self.sim.model.body_mass.clone()
        else:
            self.morph = self.nominal_morph
            self._nom_mass = self._base_mass.clone()
        return self.morph

    def _randomize_hidden_xi(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        dev = self.device
        r_len = self.morph.length_scale
        m_ratio = self.morph.mass / 33.341142

        mu_static = torch.empty(n, device=dev).uniform_(0.3, 1.6, generator=self.torch_rng)
        mu_dyn = torch.empty(n, device=dev).uniform_(0.3, 1.2, generator=self.torch_rng)
        com_x = torch.empty(n, device=dev).uniform_(-0.025 * r_len, 0.025 * r_len, generator=self.torch_rng)
        com_y = torch.empty(n, device=dev).uniform_(-0.05 * r_len, 0.05 * r_len, generator=self.torch_rng)
        com_z = torch.empty(n, device=dev).uniform_(-0.05 * r_len, 0.05 * r_len, generator=self.torch_rng)
        hand_payload = torch.empty(n, device=dev).uniform_(0.0, 1.0 * m_ratio, generator=self.torch_rng)
        j_off = torch.empty(n, self.morph.num_native_joints, device=dev).uniform_(-0.01, 0.01, generator=self.torch_rng)
        damp_mult = torch.empty(n, device=dev).uniform_(0.7, 1.5, generator=self.torch_rng)

        self._joint_offset_native[env_ids] = j_off
        m = self.sim.model
        m.geom_friction[env_ids, :, 0] = self._base_geom_friction[env_ids, :, 0] * mu_static.unsqueeze(-1)
        J_n = self.morph.num_native_joints
        m.dof_frictionloss[env_ids, 6 : 6 + J_n] = self._base_frictionloss[env_ids, 6 : 6 + J_n] * mu_dyn.unsqueeze(-1)
        m.dof_damping[env_ids, 6 : 6 + J_n] = self._base_damping[env_ids, 6 : 6 + J_n] * damp_mult.unsqueeze(-1)
        m.body_ipos[env_ids, self._torso_bid, 0] = self._base_ipos[env_ids, self._torso_bid, 0] + com_x
        m.body_ipos[env_ids, self._torso_bid, 1] = self._base_ipos[env_ids, self._torso_bid, 1] + com_y
        m.body_ipos[env_ids, self._torso_bid, 2] = self._base_ipos[env_ids, self._torso_bid, 2] + com_z
        m.body_mass[env_ids, self._lhand_bid] = self._nom_mass[env_ids, self._lhand_bid] + 0.5 * hand_payload
        m.body_mass[env_ids, self._rhand_bid] = self._nom_mass[env_ids, self._rhand_bid] + 0.5 * hand_payload

        self.xi_hidden[env_ids] = torch.stack(
            (
                (mu_static - 0.95) / 0.4,
                (mu_dyn - 0.75) / 0.3,
                com_x / max(0.025 * r_len, 1e-4),
                com_y / max(0.05 * r_len, 1e-4),
                com_z / max(0.05 * r_len, 1e-4),
                hand_payload / max(1.0 * m_ratio, 1e-3),
                j_off.mean(dim=-1) / 0.01,
                (damp_mult - 1.1) / 0.3,
            ),
            dim=-1,
        )

    def reset_envs(self, env_ids: torch.Tensor) -> None:
        n = env_ids.shape[0]
        if n == 0:
            return
        self._randomize_hidden_xi(env_ids)
        clip_ids = torch.randint(0, self.num_clips, (n,), device=self.device, generator=self.torch_rng)
        c_start = self.clip_start[clip_ids]
        c_len = self.clip_len[clip_ids]
        max_off = (c_len - 64).clamp(min=1)
        rand_u = torch.rand(n, device=self.device, generator=self.torch_rng)
        frames = c_start + (rand_u * max_off.float()).long()
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev_slot[env_ids] = 0.0

        self.sim.reset(env_ids)
        root_pose = torch.cat((self.ref_root_p[frames], self.ref_root_quat[frames]), dim=-1)
        root_vel = torch.cat((self.ref_root_v_w[frames], self.ref_root_w_w[frames]), dim=-1)
        self.robot.write_root_state_to_sim(torch.cat((root_pose, root_vel), dim=-1), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(
            self.ref_q_native[frames], self.ref_qd_native[frames], env_ids=env_ids
        )
        self.sim.forward()
        self.scene.update(0.0)

    def reset_all(self) -> None:
        self.reset_envs(torch.arange(self.num_envs, device=self.device))

    def get_wav_state(self) -> WAVState:
        d = self.robot.data
        return world_tuple_to_wav_state(
            d.root_link_pos_w,
            d.root_link_quat_w,
            d.root_link_lin_vel_w,
            d.root_link_ang_vel_w,
            d.joint_pos,
            d.joint_vel,
            self.morph.native_to_slot,
        )

    def get_pd_ref_action_canonical(self, noise_std: float = 0.05) -> torch.Tensor:
        c_end = self.clip_end[self.clip_id_of_frame[self.f]]
        f1 = torch.minimum(self.f + 1, c_end)
        a_canon = (self._ref_q_slot[f1] - self.morph.default_q_slot.unsqueeze(0)) * self.morph.slot_mask.unsqueeze(0)
        if noise_std > 0.0:
            a_canon = a_canon + torch.randn_like(a_canon) * noise_std * self.morph.slot_mask.unsqueeze(0)
        return a_canon

    def get_ref_window(self, f: torch.Tensor, state: WAVState, deterministic: bool = False) -> torch.Tensor:
        B = f.shape[0]
        offsets = sample_ref_offsets(B, self.device, deterministic=deterministic)
        c_end = self.clip_end[self.clip_id_of_frame[f]]
        fut = torch.minimum(f.unsqueeze(-1) + offsets, c_end.unsqueeze(-1))
        return build_ref_window(
            self.ref_body_p[fut],
            self.ref_body_R[fut],
            self._ref_q_slot[fut],
            offsets,
            state.root_pos,
            state.root_quat,
            self.morph.length_scale,
            self.morph.slot_mask,
        )

    def get_ref_step_targets(self, f: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        f_clamped = f.clamp(0, self.num_frames - 1)
        return (
            self.ref_body_p[f_clamped],
            self.ref_body_quat[f_clamped],
            self.ref_body_v[f_clamped],
            self.ref_body_w[f_clamped],
        )

    def step_canonical(self, a_canon: torch.Tensor) -> Dict[str, torch.Tensor]:
        a_masked = a_canon * self.morph.slot_mask.unsqueeze(0)
        a_rad_nat = canonical_action_to_native(
            a_masked, torch.ones_like(self.morph.action_scale_native), self.morph.native_to_slot
        )
        q_target = self.morph.default_q_native.unsqueeze(0) + a_rad_nat + self._joint_offset_native
        for _ in range(self._decimation):
            self.robot.set_joint_position_target(q_target)
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(self._physics_dt)

        self.a_prev_slot = a_masked.detach()
        c_end = self.clip_end[self.clip_id_of_frame[self.f]]
        f1 = torch.minimum(self.f + 1, c_end)
        self.f = f1
        self.ep_step += 1

        st = self.get_wav_state()
        ref_z = self.ref_root_p[f1, 2]
        thresh_z = 0.45 * max(self.morph.length_scale, 0.4)
        bad = ~(torch.isfinite(st.q).all(-1) & torch.isfinite(st.root_pos).all(-1)) | (st.root_pos.abs() > 1e3).any(-1)
        fell = ((st.root_pos[:, 2] - ref_z).abs() > thresh_z) | (st.projected_gravity()[:, 2] > -0.2) | bad
        done = fell | (f1 >= c_end) | (self.ep_step >= 500)
        return {
            "state": st,
            "done": done,
            "term": fell,
            "f": f1.clone(),
            "clip_id": self.clip_id_of_frame[f1],
            "xi": self.xi_hidden.clone(),
        }

    def close(self) -> None:
        del self.sim
        del self.scene
        del self.robot
