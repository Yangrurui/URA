"""Strict black-box Hardware-Mismatch "Quasi-Real" Target Environment (Adam V2 on MuJoCo-Warp).

Key security & scientific guarantees:
1. Strictly read-only reuse of /root/PartyMimic assets & TrackingSim.
2. Zero privilege leakage: public reset()/step() outputs contain ONLY real-robot measurable
   proprioception (68-D), PartyMimic non-privileged obs (87-D), reference motion goal (65-D),
   and noisy estimated base state (4-D / WAVState). Ground-truth mismatch parameters (wear damping,
   dry friction, torque/gain decay, delay, backlash, payload, CoM shift) NEVER leave the simulator.
3. Three standard mismatch profiles:
   - nominal:      Clean baseline
   - suite_a_worn: 8 leg hip+knee joints total damping 3x Kd (+2 Kd viscous wear) + lower-body dry friction 2.5x
   - suite_b_aged: Compound aged quasi-real unit (3x Kd wear + 2.5x dry friction + 0.72x torque/kp/kd decay
                   + 4-substep [20ms] actuator delay + +-0.02 rad backlash deadzone
                   + +6 kg torso payload & (+0.06, +0.04, +0.03) m CoM shift)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Sequence

import torch

if "/root/PartyMimic/src" not in sys.path:
    sys.path.insert(0, "/root/PartyMimic/src")

from ..actuators import graph_control, vector_control
from ..fk import DifferentiableFK
from ..graph import capture
from ..reference import Reference, initial_frames
from ..interfaces import (
    CONTROL_DT,
    WAVState,
    canonical_action_to_native,
    mat_to_quat,
    mv3,
    native_to_canonical,
    quat_to_mat,
    world_tuple_to_wav_state,
)
from ..morphology import RobotMorphology, build_morphology
from .clips import ClipSpec, build_sliced_motion_lib

PARTYMIMIC_CKPT_250K: str = (
    "/root/PartyMimic/logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt"
)

# Adam V2 joint index groups (out of 25 native joints)
# 0..5: L hipPitch, hipRoll, hipYaw, knee, anklePitch, ankleRoll
# 6..11: R hipPitch, hipRoll, hipYaw, knee, anklePitch, ankleRoll
HIP_KNEE_8_INDICES: tuple[int, ...] = (0, 1, 2, 3, 6, 7, 8, 9)
LOWER_BODY_12_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
UPPER_BODY_13_INDICES: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)


@dataclass(frozen=True)
class MismatchProfile:
    name: str
    hip_knee_wear_kd_add_mult: float = 0.0   # adds (mult * nominal_kd) passive damping; 2.0 => 3x total Kd
    lower_friction_mult: float = 1.0         # multiplies dof_frictionloss on 12 leg joints
    upper_friction_mult: float = 1.0         # multiplies dof_frictionloss on 13 waist/arm joints
    torque_scale: float = 1.0                # scales force_limit & 4-quadrant T-N envelope
    kp_scale: float = 1.0                    # scales actuator stiffness
    kd_scale: float = 1.0                    # scales actuator damping
    action_delay_substeps: int = 0           # integer physics substep delay (each substep = 5 ms)
    backlash_rad: float = 0.0                # symmetric mechanical deadzone half-width (rad)
    torso_payload_kg: float = 0.0            # added mass on waistYaw_link (kg)
    torso_com_shift_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_encoder_offset_std: float = 0.0    # optional fixed unannounced encoder zero bias (rad)
    foot_friction: float = 1.0               # ground/foot contact friction


MISMATCH_PROFILES: dict[str, MismatchProfile] = {
    "nominal": MismatchProfile(name="nominal"),
    "suite_a_worn": MismatchProfile(
        name="suite_a_worn",
        hip_knee_wear_kd_add_mult=2.0,  # +2 Kd passive wear -> total 3x Kd on 8 hip+knee joints
        lower_friction_mult=2.5,
        upper_friction_mult=1.0,
        torque_scale=1.0,
        kp_scale=1.0,
        kd_scale=1.0,
        action_delay_substeps=0,
        backlash_rad=0.0,
        torso_payload_kg=0.0,
        torso_com_shift_m=(0.0, 0.0, 0.0),
    ),
    "suite_b_aged": MismatchProfile(
        name="suite_b_aged",
        hip_knee_wear_kd_add_mult=2.0,  # +2 Kd wear on 8 hip+knee joints
        lower_friction_mult=2.5,
        upper_friction_mult=1.5,
        torque_scale=0.72,
        kp_scale=0.72,
        kd_scale=0.72,
        action_delay_substeps=4,        # 20 ms actuator lag (1 full control step)
        backlash_rad=0.02,              # +-0.02 rad mechanical backlash deadzone
        torso_payload_kg=6.0,           # +6 kg torso payload
        torso_com_shift_m=(0.06, 0.04, 0.03),
    ),
}


def get_mismatch_profile(name: str) -> MismatchProfile:
    if name not in MISMATCH_PROFILES:
        raise ValueError(f"Unknown mismatch profile {name!r}; expected one of {tuple(MISMATCH_PROFILES.keys())}")
    return MISMATCH_PROFILES[name]


@dataclass
class BlackBoxStepOutput:
    """Strictly privilege-free observation bundle returned by BlackBoxTargetEnv."""

    obs_proprio: torch.Tensor        # (N, 68) [q(31), qd(31), w_body(3), g_body(3)]
    base_state_est: torch.Tensor     # (N, 4)  [z_est/r, v_heading_est/r]
    wav_state_est: WAVState          # privilege-free estimated canonical state
    pm_obs: torch.Tensor             # (N, 87) PartyMimic non-privileged actor obs
    pm_goal: torch.Tensor            # (N, 65) PartyMimic reference goal
    clip_id: torch.Tensor            # (N,) long
    frame_idx: torch.Tensor          # (N,) long
    done: torch.Tensor               # (N,) bool
    fell: torch.Tensor               # (N,) bool

    def clone(self):
        return BlackBoxStepOutput(**{name: field.clone() for name, field in vars(self).items()})


def load_partymimic_policy(
    ckpt_path: str = PARTYMIMIC_CKPT_250K,
    device: str = "cuda:0",
):
    """Read-only loader for PartyMimic 250k Adam V2 Policy (returns policy, ckpt_args)."""
    from partymimic.adam_v2.adam_v2_constants import SPEC as robot
    from partymimic.mdp import obs_dim
    from partymimic.networks import Policy, policy_kwargs

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a_ = ck["args"]
    K = a_["goal_frames"]
    Hh = a_["hist"]
    o_dim = obs_dim(robot.num_joints, a_.get("interface", "joint"), a_.get("obs_err", "none"))
    g_dim = K * (15 + 2 * robot.num_joints)
    enc_h = [int(x) for x in a_["enc_hidden"].split(",")]
    dec_h = [int(x) for x in a_["dec_hidden"].split(",")]
    pi = Policy(
        o_dim,
        g_dim,
        robot.num_joints,
        hist=Hh,
        enc_hidden=enc_h,
        dec_hidden=dec_h,
        **policy_kwargs(a_, robot),
    ).to(device)
    pi.load_state_dict(ck["pi"])
    pi.eval()
    return pi, a_


def command_age(delay: int, substep: int, decimation: int) -> int:
    """Age in control ticks of the command in effect at this physics substep."""
    return min(3, max(0, (delay - substep + decimation - 1) // decimation))


class AdamGeometry:
    """Nominal geometry only. No simulator, actuator tables, clips or mutable episode state."""

    def __init__(self, device):
        from partymimic.adam_v2.adam_v2_constants import SPEC
        from partymimic.kinematics import Kinematics

        self.device = torch.device(device)
        self.morph = build_morphology("adam_v2", device=device)
        self.fk = DifferentiableFK(self.morph, device=device)
        self.kin = Kinematics(SPEC, device)


class BlackBoxTargetEnv:
    """Black-box Hardware-Mismatch Target Environment wrapping PartyMimic TrackingSim.

    Never exposes true mismatch physics parameters (xi / model fields) through any public API.
    """

    def __init__(
        self,
        clips: Sequence[ClipSpec],
        profile: str | MismatchProfile = "nominal",
        num_envs: int | None = None,
        device: str = "cuda:0",
        estimator_mode: str = "clean",  # "clean" | "low" (0.05/0.03) | "high" (0.15/0.10)
        end_hold_frames: int = 0,
        seed: int = 0,
        *,
        geometry: AdamGeometry | None = None,
    ):
        from partymimic.adam_v2.adam_v2_constants import SPEC as robot
        from partymimic.dr import XiLayout
        from partymimic.env import DECIMATION, PHYSICS_DT, TrackingSim, make_sim
        from partymimic.mdp import MDP, RewardCfg

        self.device = device
        self.clips = list(clips)
        self.num_clips = len(self.clips)
        self.num_envs = int(num_envs if num_envs is not None else self.num_clips)
        self.profile_name = profile.name if isinstance(profile, MismatchProfile) else str(profile)
        self._profile = profile if isinstance(profile, MismatchProfile) else get_mismatch_profile(profile)
        self._estimator_mode = estimator_mode
        self._decimation = DECIMATION
        self._physics_dt = PHYSICS_DT
        self._rng = torch.Generator(device=device)
        self._rng.manual_seed(seed)

        geometry = geometry or AdamGeometry(device)
        if geometry.device != torch.device(device):
            raise ValueError("Adam geometry and simulator must share a device")
        self.morph = geometry.morph
        self.fk = geometry.fk

        self._robot_spec = robot
        self._kin = geometry.kin
        self._motion = build_sliced_motion_lib(self.clips, self._kin, device, end_hold_frames=end_hold_frames)
        self._slots = torch.as_tensor(self.morph.native_to_slot, device=device)
        columns = self._build_reference()
        self._shapes = {key: x.shape[1:] for key, x in columns.items()}
        self._widths = [shape.numel() for shape in self._shapes.values()]
        self._packed = torch.cat([x.flatten(1) for x in columns.values()], dim=-1)
        self._reference = ref = self._unpack(self._packed)
        self.reference = Reference(
            ref["root_pos"], ref["body_pos_w"], ref["body_rot_w"], ref["body_quat_w"],
            ref["body_lin_vel_w"], ref["body_ang_vel_w"], ref["q_slot"], self._motion.clip_end,
        )
        self._xi_layout = XiLayout(robot, device)
        self._mdp = MDP(
            self._kin,
            self._motion,
            torch.tensor(robot.default_joint_pos_list(), device=device),
            self._xi_layout.dim,
            sensing=robot.sensing,
            cfg=RewardCfg(contact_z=robot.contact_z),
            xi_slices=self._xi_layout.slices,
        )

        # Build stock TrackingSim with randomize=False (clean nominal init, then apply hidden mismatch!)
        sim_cfg = make_sim(robot, njmax=384)
        self._sim_env = TrackingSim(
            sim_cfg,
            self.num_envs,
            robot,
            self._motion,
            self._mdp,
            device,
            eval_mode=True,
            randomize=False,
        )

        # Internal hidden actuator delay ring buffer (supports up to 12 substeps = 60 ms)
        J = self.morph.num_native_joints
        self._target_hist = torch.zeros(self.num_envs, 4, J, device=device)
        self._backlash_state = self.morph.default_q_native.unsqueeze(0).expand(self.num_envs, -1).clone()
        self._vel_bias = torch.zeros(self.num_envs, 3, device=device)
        self._pos_drift = torch.zeros(self.num_envs, 3, device=device)
        self._clip_of = torch.arange(self.num_envs, device=device) % self.num_clips
        self._clip_end = self._motion.clip_end[self._clip_of]
        self._a_prev_native = torch.zeros(self.num_envs, J, device=device)
        self._done = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self._fell = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
        self._ep_step = torch.zeros(self.num_envs, dtype=torch.long, device=device)

        # Apply hidden hardware mismatch directly onto MuJoCo-Warp tensors (strictly private!)
        self._apply_hidden_mismatch()
        self._control, self._motors = vector_control(self._sim_env)
        self._readout_graph = self._step_graph = None
        self._dynamics = None
        self._goals = None
        self._warmups = 0
        self._replay_readout = (
            torch.device(device).type == "cuda" and estimator_mode == "clean" and not self._sim_env.pipe.stateful
            and os.getenv("URA_CUDA_GRAPHS", "1") == "1"
        )

        sim = self._sim_env.sim
        self._graph_control = None
        if (self._control is not None and self._replay_readout and sim.use_cuda_graph
                and not sim.nan_guard.enabled and os.getenv("URA_CONTROL_GRAPH", "1") == "1"):
            self._control = graph_control(self._control, self._motors, sim.data)
            self._graph_control = self._control

    def _apply_hidden_mismatch(self) -> None:
        prof = self._profile
        sim = self._sim_env.sim
        ent = self._sim_env.robot
        # Expand shared MuJoCo-Warp model fields to per-world tensors before in-place mutation
        sim.expand_model_fields(
            ("body_inertia", "body_ipos", "body_mass", "dof_damping", "dof_frictionloss", "geom_friction")
        )

        # 1) Joint passive viscous damping wear (+mult * nominal_kd on 8 hip+knee joints)
        if prof.hip_knee_wear_kd_add_mult != 0.0:
            kd_nom_native = torch.tensor(
                [float(self.morph.kd_slot[self.morph.native_to_slot[k]].item()) for k in range(self.morph.num_native_joints)],
                dtype=torch.float32,
                device=self.device,
            )
            for j in HIP_KNEE_8_INDICES:
                sim.model.dof_damping[:, 6 + j] += prof.hip_knee_wear_kd_add_mult * kd_nom_native[j]

        # 2) Dry friction wear (dof_frictionloss)
        if prof.lower_friction_mult != 1.0:
            for j in LOWER_BODY_12_INDICES:
                sim.model.dof_frictionloss[:, 6 + j] *= prof.lower_friction_mult
        if prof.upper_friction_mult != 1.0:
            for j in UPPER_BODY_13_INDICES:
                sim.model.dof_frictionloss[:, 6 + j] *= prof.upper_friction_mult

        # 3) Foot/contact friction
        if prof.foot_friction != 1.0:
            sim.model.geom_friction[:, :, 0] *= prof.foot_friction

        # 4) Actuator kp, kd, force_limit & 4-quadrant T-N envelope scaling
        for act in ent.actuators:
            if prof.kp_scale != 1.0 and act.stiffness is not None:
                act.stiffness.mul_(prof.kp_scale)
            if prof.kd_scale != 1.0 and act.damping is not None:
                act.damping.mul_(prof.kd_scale)
            if prof.torque_scale != 1.0:
                if act.force_limit is not None:
                    act.force_limit.mul_(prof.torque_scale)
                for attr in (
                    "_fwd_mot_eff",
                    "_rev_mot_eff",
                    "_fwd_brk_eff",
                    "_rev_brk_eff",
                    "_mot_end_eff",
                    "_brk_end_eff",
                    "_mot_slopes",
                    "_brk_slopes",
                ):
                    val = getattr(act, attr, None)
                    if isinstance(val, torch.Tensor):
                        val.mul_(prof.torque_scale)

        # 5) Torso extra payload & CoM shift on waistYaw_link
        if prof.torso_payload_kg != 0.0 or any(abs(c) > 0 for c in prof.torso_com_shift_m):
            bid = int(ent.indexing.body_ids[ent.body_names.index("waistYaw_link")].item())
            old_m = sim.model.body_mass[:, bid].clone()
            new_m = old_m + prof.torso_payload_kg
            ratio = (new_m / old_m.clamp(min=1e-6)).unsqueeze(-1)
            sim.model.body_mass[:, bid] = new_m
            sim.model.body_inertia[:, bid, :] *= ratio
            shift = torch.tensor(prof.torso_com_shift_m, dtype=torch.float32, device=self.device)
            sim.model.body_ipos[:, bid, :] += shift.unsqueeze(0)
            import mujoco_warp as mjwarp
            if hasattr(mjwarp, "set_const"):
                mjwarp.set_const(sim.wp_model, sim.wp_data)

    def _apply_backlash(self, q_cmd: torch.Tensor) -> torch.Tensor:
        dz = self._profile.backlash_rad
        if dz <= 0.0:
            return q_cmd
        diff = q_cmd - self._backlash_state
        # Symmetric play/backlash operator: output follows only outside +-dz deadband
        new_pos = torch.where(
            diff > dz,
            q_cmd - dz,
            torch.where(diff < -dz, q_cmd + dz, self._backlash_state),
        )
        if torch.is_grad_enabled():
            self._backlash_state = new_pos
        else:
            self._backlash_state.copy_(new_pos)
        return new_pos

    def _sample_estimator_noise(self, env_ids: torch.Tensor) -> None:
        self._pos_drift[env_ids] = 0.0
        if self._estimator_mode == "clean":
            self._vel_bias[env_ids] = 0.0
        elif self._estimator_mode == "low":
            self._vel_bias[env_ids] = torch.randn((len(env_ids), 3), device=self.device, generator=self._rng) * 0.03
        elif self._estimator_mode == "high":
            self._vel_bias[env_ids] = torch.randn((len(env_ids), 3), device=self.device, generator=self._rng) * 0.10
        else:
            raise ValueError(f"Unknown estimator_mode: {self._estimator_mode!r}")

    def _build_step_output(self, state=None) -> BlackBoxStepOutput:
        sim = self._sim_env
        S = sim.state() if state is None else state
        p, R, v_w, w_w, q_nat, qd_nat = S
        wav = world_tuple_to_wav_state(p, R, v_w, w_w, q_nat, qd_nat, self._slots)

        # Apply optional estimator noise strictly to base_state (root_lin_vel & root_pos)
        if self._estimator_mode != "clean":
            v_std = 0.05 if self._estimator_mode == "low" else 0.15
            z_std = 0.01 if self._estimator_mode == "low" else 0.02
            v_noise = torch.randn(wav.root_lin_vel.shape, device=self.device, generator=self._rng) * v_std
            v_est = wav.root_lin_vel + self._vel_bias + v_noise
            # Integrate xy drift in heading frame
            H = wav.heading_mat()
            self._pos_drift[:, :2] += mv3(H, self._vel_bias + v_noise)[:, :2] * CONTROL_DT
            z_noise = torch.randn((self.num_envs,), device=self.device, generator=self._rng) * z_std
            p_est = wav.root_pos.clone()
            p_est[:, :2] += self._pos_drift[:, :2]
            p_est[:, 2] += z_noise
            wav_est = WAVState(
                q=wav.q,
                qd=wav.qd,
                root_pos=p_est,
                root_quat=wav.root_quat,
                root_lin_vel=v_est,
                root_ang_vel=wav.root_ang_vel,
            )
        else:
            wav_est = wav

        if not sim.pipe.stateful and not sim.randomize and sim._fast_obs_c is None:
            pm_obs = self._mdp.obs(S, sim.a_prev, sim.xi, sim.f)
        else:
            pm_obs = sim.observe()
        pm_goal = self._motion.goal(sim.f, 1) if self._goals is None else self._goals[sim.f]
        return BlackBoxStepOutput(
            obs_proprio=wav_est.proprio_obs(),
            base_state_est=wav_est.base_state_token(self.morph.length_scale),
            wav_state_est=wav_est,
            pm_obs=pm_obs,
            pm_goal=pm_goal,
            clip_id=self._clip_of.clone(),
            frame_idx=self._sim_env.f.clone(),
            done=self._done.clone(),
            fell=self._fell.clone(),
        )

    def reset(
        self,
        clip_indices: torch.Tensor | None = None,
        start_offsets: torch.Tensor | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> BlackBoxStepOutput:
        """Reset all (or subset) environments to start of assigned clips."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if clip_indices is not None:
            self._clip_of[env_ids] = clip_indices.to(self.device)
        else:
            self._clip_of[env_ids] = env_ids % self.num_clips
        self._clip_end[env_ids] = self._motion.clip_end[self._clip_of[env_ids]]

        starts = self._motion.clip_start[self._clip_of[env_ids]]
        frames = initial_frames(starts, self._clip_end[env_ids], start_offsets)

        self._sim_env.done_eval[env_ids] = False
        self._sim_env.failed_eval[env_ids] = False
        self._sim_env.reset(env_ids, frames)
        self._sim_env._obs = None

        state = self._sim_env.state()
        q_init = state[4][env_ids]
        self._target_hist[env_ids] = q_init.unsqueeze(1).expand(-1, 4, -1)
        self._backlash_state[env_ids] = q_init
        self._a_prev_native[env_ids] = 0.0
        self._done[env_ids] = False
        self._fell[env_ids] = False
        self._ep_step[env_ids] = 0
        self._sample_estimator_noise(env_ids)
        return self._build_step_output(state)

    def step(self, action: torch.Tensor, action_space: str = "pm_raw") -> BlackBoxStepOutput:
        """Advance black-box target environment by 1 control step (50 Hz = 4 physics substeps).

        Args:
            action: (N, 25) raw PartyMimic action if action_space == "pm_raw",
                    or (N, 31) canonical radian offset if action_space == "canonical".
        """
        if action_space == "canonical":
            a_pm = canonical_action_to_native(action, self.morph.action_scale_native, self._slots)
        elif action_space == "pm_raw":
            a_pm = action
        else:
            raise ValueError(f"Unknown action_space: {action_space!r}")

        if not self._replay_readout or torch.is_grad_enabled():
            self._step_graph = None
            self._advance(a_pm)
            return self._readout()
        if self._warmups < 3:
            self._warmups += 1
            self._advance(a_pm)
            return self._readout()
        if (self._control is not None and self._control is self._graph_control
                and a_pm.shape == self._a_prev_native.shape and a_pm.dtype == self._a_prev_native.dtype):
            return self._replay_step(a_pm)
        self._advance(a_pm)
        if self._readout_graph is None:
            with capture(torch.cuda.Stream(device=self.device)) as graph:
                self._snapshot = self._readout()
            self._readout_graph = graph
        self._readout_graph.replay()
        return self._snapshot.clone()

    def _replay_step(self, action):
        if self._step_graph is None:
            self._capture_step(action)
        else:
            self._step_action.copy_(action)
        self._sim_env._obs = None
        self._step_graph.replay()
        return self._step_snapshot.clone()

    def _capture_step(self, action):
        """Capture all four integrations on Torch's stream, including Warp solver loops."""
        import mujoco
        import warp as wp
        from . import _small_step

        sim = self._sim_env.sim
        self._step_action = action.clone()
        stream = torch.cuda.Stream(device=self.device)
        warp_stream = wp.stream_from_torch(stream)
        # Nested graph launches cannot record the conditional solver nodes.
        # Only this instance changes, and only during capture.
        previous = sim.use_cuda_graph
        opt = sim.wp_model.opt
        flags = opt.disableflags
        skip_sensors = self._skip_unused_sensors()
        self._dynamics = _small_step.prepare(sim, action.device) if skip_sensors else None
        # At width one, the native matrix product rounds differently from bmm.
        if self._dynamics is not None and self.num_envs == 2 and self._goals is None:
            # The PM goal depends only on immutable clip frames and their end indices.
            frames = torch.arange(self._motion.num_frames, device=action.device)
            self._goals = self._motion.goal(frames, 1)
        try:
            sim.use_cuda_graph = False
            if skip_sensors:
                opt.disableflags = int(flags) | int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
            with wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False), capture(stream) as graph:
                with wp.ScopedCapture(stream=warp_stream, external=True, capture_mode=wp.CaptureMode.GLOBAL) as kernels:
                    self._advance(self._step_action, capturing=True)
                    self._step_snapshot = self._readout()
        finally:
            opt.disableflags = flags
            sim.use_cuda_graph = previous
        self._warp_kernels = kernels.graph
        self._step_graph = graph

    def _skip_unused_sensors(self):
        """The stateless Adam observer reads free-joint state, never MuJoCo sensor channels."""
        from mjlab.sensor.builtin_sensor import BuiltinSensor

        env = self._sim_env
        if env.pipe.stateful or env.spec.sensing.imu is not None or env.randomize or env.w_contact:
            return False
        # Only the passive views of channels declared in the original XML.
        if env.sim.mj_model.nplugin or os.getenv("URA_SKIP_UNUSED_SENSORS", "1") != "1":
            return False
        callbacks = getattr(env.sim.wp_model, "callback", None)
        if callbacks is None or any(v is not None for v in vars(callbacks).values()):
            return False
        return all(type(s) is BuiltinSensor and s.cfg is None for s in env.scene.sensors.values())

    def _set_control(self, target, capturing):
        if self._control is None:
            self._sim_env.robot.set_joint_position_target(target)
            self._sim_env.scene.write_data_to_sim()
            return
        data = self._sim_env.sim.data
        torque = self._control(data.qpos, data.qvel, target, None, None, None, 0, *self._motors)
        # Index before copying so a TorchArray cannot switch streams mid-capture.
        if capturing:
            data.ctrl[:, :].copy_(torque)
        else:
            data.ctrl[:, :] = torque

    def _advance(self, a_pm, capturing=False):
        target_new = self.morph.default_q_native.unsqueeze(0) + self.morph.action_scale_native.unsqueeze(0) * a_pm
        delay = int(self._profile.action_delay_substeps)
        dec = self._decimation
        physics = self._dynamics if capturing and self._dynamics is not None else self._sim_env.sim

        for sub in range(dec):
            age = command_age(delay, sub, dec)
            t_sub = self._target_hist[:, age - 1] if age else target_new
            t_eff = self._apply_backlash(t_sub)
            self._set_control(t_eff, capturing)
            physics.step()
            self._sim_env.scene.update(self._physics_dt)

        history = torch.cat((target_new[:, None], self._target_hist[:, :-1]), dim=1)
        if torch.is_grad_enabled():
            self._target_hist = history
        else:
            self._target_hist.copy_(history)

        self._sim_env.a_prev2.copy_(self._sim_env.a_prev)
        self._sim_env.a_prev.copy_(a_pm)
        self._a_prev_native.copy_(a_pm)
        self._sim_env._obs = None

    def _step_state(self):
        """Read the current free joint. Derived body frames lag by a physics tick."""
        sim = self._sim_env
        if self._dynamics is None:
            return sim.state()
        # The same normalized wxyz convention as TrackingSim, using the active
        # rotation kernel. Retain both frame transforms and the native joint map.
        robot, data = sim.robot, sim.sim.data
        pose = data.qpos[:, robot.indexing.free_joint_q_adr]
        vel = data.qvel[:, robot.indexing.free_joint_v_adr]
        pos = pose[:, :3] - sim.scene.env_origins
        rot = quat_to_mat(pose[:, 3:7])
        return (pos, rot, vel[:, :3], mv3(rot, vel[:, 3:6]),
                robot.data.joint_pos, robot.data.joint_vel)

    def _readout(self):
        f1 = torch.minimum(self._sim_env.f + 1, self._clip_end)
        self._sim_env.f.copy_(f1)
        self._ep_step += 1

        S1 = self._step_state()
        p1 = S1[0]
        term = self._mdp.termination(S1, f1)
        bad = ~(torch.isfinite(p1).all(-1) & torch.isfinite(S1[4]).all(-1)) | (p1.abs() > 1e3).any(-1)
        fell_now = term | bad
        clip_done = f1 >= self._clip_end
        self._fell |= fell_now & ~self._done
        self._done |= fell_now | clip_done
        return self._build_step_output(S1)

    def eval_mocap_state(self):
        """Unfiltered evaluation snapshot. The simulator may reuse its storage at the next step."""
        pos, rot, _, _, joints, _ = self._sim_env.state()
        return pos.clone(), mat_to_quat(rot), native_to_canonical(joints, self._slots), self._sim_env.f.clone()

    def evaluation_pose(self, out):
        """Reuse the clean pre-step readout only when it is the unfiltered pose."""
        if self._estimator_mode != "clean":
            return self.eval_mocap_state()
        state = out.wav_state_est
        return state.root_pos.clone(), state.root_quat.clone(), state.q.clone(), out.frame_idx.clone()

    def eval_mocap_pose(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluation-ONLY MoCap pose readout (robot & reference world poses for offline metric scoring).

        Returns:
            robot_body_pos (N, 14, 3), ref_body_pos (N, 14, 3),
            robot_root_quat (N, 4), ref_root_quat (N, 4),
            robot_q_slot (N, 31), ref_q_slot (N, 31)
        """
        p, quat, slots, f = self.eval_mocap_state()
        bp, _, _ = self.fk(p, quat, slots)
        ref = self._reference
        return bp, ref["body_pos_w"][f], quat, ref["root_quat"][f], slots, ref["q_slot"][f]

    def get_reference_clip_length(self, clip_idx: int) -> int:
        return int(self._motion.clip_len[clip_idx].item())

    @torch.no_grad()
    def _build_reference(self):
        """The sliced motion is immutable for this environment's lifetime, including resets."""
        motion = self._motion
        q = native_to_canonical(motion.q, self._slots)
        qd = native_to_canonical(motion.qd, self._slots)
        quat = mat_to_quat(motion.root_R)
        # Keep the small-batch matmul layout used by the Adam adaptation checkpoint.
        bp, bq, rot, bv, bw = self.fk.reference_trajectory(
            motion.root_p, quat, motion.root_v, motion.root_w, q, qd, chunk_size=32,
        )
        return {
            "root_pos": motion.root_p, "root_quat": quat, "root_R": motion.root_R,
            "root_lin_vel_w": motion.root_v, "root_ang_vel_w": motion.root_w,
            "q_slot": q, "qd_slot": qd, "body_pos_w": bp, "body_quat_w": bq,
            "body_rot_w": rot, "body_lin_vel_w": bv, "body_ang_vel_w": bw,
        }

    def _unpack(self, rows):
        return {
            key: field.unflatten(-1, shape) if len(shape) > 1 else field
            for (key, shape), field in zip(self._shapes.items(), rows.split(self._widths, dim=-1), strict=True)
        }

    def get_reference_frames(self, frame_indices: torch.Tensor) -> dict[str, torch.Tensor]:
        """Gather independent tensors from the fixed reference, never from simulated state."""
        f = frame_indices.clamp(0, self._motion.num_frames - 1)
        return self._unpack(self._packed[f])
