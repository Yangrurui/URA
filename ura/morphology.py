"""Canonical 31-slot joint mapping and 722-D dimensionless morphology descriptor (kappa_r).

Supports:
- adam_v2 (PNDbotics Adam V2, 25-DoF, 58.75 kg)
- unitree_g1 (Unitree G1, 29-DoF, 33.34 kg, loaded natively from mjlab asset_zoo)
Plus nominal-spec randomization matching SPEC.md Section 3.4:
  kp, kd, tau_max, vel_max ~ U[0.7, 1.3]; armature ~ U[0.5, 2.0]; mass ~ U[0.8, 1.2];
  plus optional 5% log-normal tolerance noise on kappa_r.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Mapping

import mujoco
import numpy as np
import torch

from .interfaces import (
    CHAIN_NAMES,
    MORPH_DIM,
    MORPH_GLOBAL_FEAT_DIM,
    MORPH_SLOT_FEAT_DIM,
    NUM_SLOTS,
    SLOT_CHAIN_DEPTH,
    SLOT_CHAIN_IDX,
    SLOT_NAME_TO_IDX,
    SLOT_NAMES,
    TRACKED_BODY_CANONICAL_NAMES,
)

GRAVITY: float = 9.81
G1_REF_HEIGHT: float = 1.27  # Unitree G1 nominal height (m)
G1_REF_MASS: float = 33.341142  # Unitree G1 nominal mass (kg)

ADAM_V2_MJCF: str = "/root/PartyMimic/assets/adam_v2/adam2_0731.xml"
UNITREE_G1_MJCF: str = (
    "/root/PartyMimic/.venv/lib/python3.13/site-packages/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
)

# Native joint name -> canonical 31-slot name (explicitly handles Adam V2 waist Roll/Pitch/Yaw order!)
ADAM_V2_JOINT_TO_SLOT: dict[str, str] = {
    "hipPitch_left_joint": "left_hip_pitch",
    "hipRoll_left_joint": "left_hip_roll",
    "hipYaw_left_joint": "left_hip_yaw",
    "knee_left_joint": "left_knee",
    "anklePitch_left_joint": "left_ankle_pitch",
    "ankleRoll_left_joint": "left_ankle_roll",
    "hipPitch_right_joint": "right_hip_pitch",
    "hipRoll_right_joint": "right_hip_roll",
    "hipYaw_right_joint": "right_hip_yaw",
    "knee_right_joint": "right_knee",
    "anklePitch_right_joint": "right_ankle_pitch",
    "ankleRoll_right_joint": "right_ankle_roll",
    "waistRoll_joint": "waist_roll",
    "waistPitch_joint": "waist_pitch",
    "waistYaw_joint": "waist_yaw",
    "shoulderPitch_left_joint": "left_shoulder_pitch",
    "shoulderRoll_left_joint": "left_shoulder_roll",
    "shoulderYaw_left_joint": "left_shoulder_yaw",
    "elbow_left_joint": "left_elbow",
    "wristYaw_left_joint": "left_wrist_yaw",
    "shoulderPitch_right_joint": "right_shoulder_pitch",
    "shoulderRoll_right_joint": "right_shoulder_roll",
    "shoulderYaw_right_joint": "right_shoulder_yaw",
    "elbow_right_joint": "right_elbow",
    "wristYaw_right_joint": "right_wrist_yaw",
}

UNITREE_G1_JOINT_TO_SLOT: dict[str, str] = {
    "left_hip_pitch_joint": "left_hip_pitch",
    "left_hip_roll_joint": "left_hip_roll",
    "left_hip_yaw_joint": "left_hip_yaw",
    "left_knee_joint": "left_knee",
    "left_ankle_pitch_joint": "left_ankle_pitch",
    "left_ankle_roll_joint": "left_ankle_roll",
    "right_hip_pitch_joint": "right_hip_pitch",
    "right_hip_roll_joint": "right_hip_roll",
    "right_hip_yaw_joint": "right_hip_yaw",
    "right_knee_joint": "right_knee",
    "right_ankle_pitch_joint": "right_ankle_pitch",
    "right_ankle_roll_joint": "right_ankle_roll",
    "waist_yaw_joint": "waist_yaw",
    "waist_roll_joint": "waist_roll",
    "waist_pitch_joint": "waist_pitch",
    "left_shoulder_pitch_joint": "left_shoulder_pitch",
    "left_shoulder_roll_joint": "left_shoulder_roll",
    "left_shoulder_yaw_joint": "left_shoulder_yaw",
    "left_elbow_joint": "left_elbow",
    "left_wrist_roll_joint": "left_wrist_roll",
    "left_wrist_pitch_joint": "left_wrist_pitch",
    "left_wrist_yaw_joint": "left_wrist_yaw",
    "right_shoulder_pitch_joint": "right_shoulder_pitch",
    "right_shoulder_roll_joint": "right_shoulder_roll",
    "right_shoulder_yaw_joint": "right_shoulder_yaw",
    "right_elbow_joint": "right_elbow",
    "right_wrist_roll_joint": "right_wrist_roll",
    "right_wrist_pitch_joint": "right_wrist_pitch",
    "right_wrist_yaw_joint": "right_wrist_yaw",
}

# 14 tracked bodies in exact TRACKED_BODY_CANONICAL_NAMES order
ADAM_V2_TRACKED_BODIES: tuple[str, ...] = (
    "base_link",
    "waistYaw_link",
    "shoulderRoll_left_link",
    "shoulderRoll_right_link",
    "elbow_left_link",
    "elbow_right_link",
    "wristYaw_left_link",
    "wristYaw_right_link",
    "hipRoll_left_link",
    "hipRoll_right_link",
    "knee_left_link",
    "knee_right_link",
    "ankleRoll_left_link",
    "ankleRoll_right_link",
)

UNITREE_G1_TRACKED_BODIES: tuple[str, ...] = (
    "pelvis",
    "torso_link",
    "left_shoulder_roll_link",
    "right_shoulder_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_hip_roll_link",
    "right_hip_roll_link",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

# Nominal actuator parameters: joint_name -> (kp, kd, armature, torque_limit, vel_limit, default_q, action_scale)
_ADAM_V2_NOMINAL_SPECS: dict[str, tuple[float, float, float, float, float, float, float]] = {
    "hipPitch_left_joint": (300.0, 8.0, 0.120, 315.0, 11.40, -0.22, 0.2625),
    "hipPitch_right_joint": (300.0, 8.0, 0.120, 315.0, 11.40, -0.22, 0.2625),
    "knee_left_joint": (300.0, 8.0, 0.120, 340.0, 11.40, 0.42, 0.2625),
    "knee_right_joint": (300.0, 8.0, 0.120, 340.0, 11.40, 0.42, 0.2625),
    "hipRoll_left_joint": (350.0, 10.0, 0.475, 200.0, 8.10, 0.0, 0.1357142857142857),
    "hipRoll_right_joint": (350.0, 10.0, 0.475, 200.0, 8.10, 0.0, 0.1357142857142857),
    "hipYaw_left_joint": (250.0, 6.0, 0.475, 180.0, 8.10, 0.0, 0.19),
    "hipYaw_right_joint": (250.0, 6.0, 0.475, 180.0, 8.10, 0.0, 0.19),
    "anklePitch_left_joint": (120.0, 3.5, 0.236, 82.0, 10.00, -0.20, 0.14583333333333334),
    "anklePitch_right_joint": (120.0, 3.5, 0.236, 82.0, 10.00, -0.20, 0.14583333333333334),
    "ankleRoll_left_joint": (80.0, 2.5, 0.099, 36.0, 15.00, 0.0, 0.21875),
    "ankleRoll_right_joint": (80.0, 2.5, 0.099, 36.0, 15.00, 0.0, 0.21875),
    "waistRoll_joint": (250.0, 8.0, 0.245, 108.0, 9.05, 0.0, 0.086),
    "waistPitch_joint": (250.0, 8.0, 0.245, 108.0, 9.05, 0.0, 0.086),
    "waistYaw_joint": (250.0, 8.0, 0.245, 108.0, 9.05, 0.0, 0.086),
    "shoulderPitch_left_joint": (80.0, 4.0, 0.245, 86.0, 11.30, 0.0, 0.26875),
    "shoulderPitch_right_joint": (80.0, 4.0, 0.245, 86.0, 11.30, 0.0, 0.26875),
    "shoulderRoll_left_joint": (80.0, 4.0, 0.245, 92.0, 10.60, 0.15, 0.26875),
    "shoulderRoll_right_joint": (80.0, 4.0, 0.245, 92.0, 10.60, -0.15, 0.26875),
    "shoulderYaw_left_joint": (80.0, 4.0, 0.245, 92.0, 10.60, 0.0, 0.26875),
    "shoulderYaw_right_joint": (80.0, 4.0, 0.245, 92.0, 10.60, 0.0, 0.26875),
    "elbow_left_joint": (60.0, 3.0, 0.155, 76.0, 10.60, -0.30, 0.2625),
    "elbow_right_joint": (60.0, 3.0, 0.155, 76.0, 10.60, -0.30, 0.2625),
    "wristYaw_left_joint": (50.0, 2.5, 0.155, 74.0, 10.60, 0.0, 0.15),
    "wristYaw_right_joint": (50.0, 2.5, 0.155, 74.0, 10.60, 0.0, 0.15),
}

# Unitree G1 29-DoF nominal specs (BeyondMimic / PartyMimic g1_constants: 10Hz natural freq, zeta=2)
def _g1_nominal_specs() -> dict[str, tuple[float, float, float, float, float, float, float]]:
    wn = 10.0 * 2.0 * math.pi
    zeta = 2.0
    arm_5020 = 0.003609725
    arm_7520_14 = 0.010177520
    arm_7520_22 = 0.025101925
    arm_4010 = 0.00425
    arm_ankle = 2.0 * arm_5020

    def entry(arm: float, eff: float, vel: float, q0: float = 0.0) -> tuple[float, float, float, float, float, float, float]:
        kp = arm * wn * wn
        kd = 2.0 * zeta * arm * wn
        scale = 0.25 * eff / kp
        return (kp, kd, arm, eff, vel, q0, scale)

    return {
        "left_hip_pitch_joint": entry(arm_7520_14, 88.0, 32.0, -0.312),
        "left_hip_roll_joint": entry(arm_7520_22, 139.0, 20.0, 0.0),
        "left_hip_yaw_joint": entry(arm_7520_14, 88.0, 32.0, 0.0),
        "left_knee_joint": entry(arm_7520_22, 139.0, 20.0, 0.669),
        "left_ankle_pitch_joint": entry(arm_ankle, 50.0, 37.0, -0.363),
        "left_ankle_roll_joint": entry(arm_ankle, 50.0, 37.0, 0.0),
        "right_hip_pitch_joint": entry(arm_7520_14, 88.0, 32.0, -0.312),
        "right_hip_roll_joint": entry(arm_7520_22, 139.0, 20.0, 0.0),
        "right_hip_yaw_joint": entry(arm_7520_14, 88.0, 32.0, 0.0),
        "right_knee_joint": entry(arm_7520_22, 139.0, 20.0, 0.669),
        "right_ankle_pitch_joint": entry(arm_ankle, 50.0, 37.0, -0.363),
        "right_ankle_roll_joint": entry(arm_ankle, 50.0, 37.0, 0.0),
        "waist_yaw_joint": entry(arm_7520_14, 88.0, 32.0, 0.0),
        "waist_roll_joint": entry(arm_ankle, 50.0, 37.0, 0.0),
        "waist_pitch_joint": entry(arm_ankle, 50.0, 37.0, 0.073),
        "left_shoulder_pitch_joint": entry(arm_5020, 25.0, 37.0, 0.2),
        "left_shoulder_roll_joint": entry(arm_5020, 25.0, 37.0, 0.2),
        "left_shoulder_yaw_joint": entry(arm_5020, 25.0, 37.0, 0.0),
        "left_elbow_joint": entry(arm_5020, 25.0, 37.0, 0.6),
        "left_wrist_roll_joint": entry(arm_5020, 25.0, 37.0, 0.0),
        "left_wrist_pitch_joint": entry(arm_4010, 5.0, 22.0, 0.0),
        "left_wrist_yaw_joint": entry(arm_4010, 5.0, 22.0, 0.0),
        "right_shoulder_pitch_joint": entry(arm_5020, 25.0, 37.0, 0.2),
        "right_shoulder_roll_joint": entry(arm_5020, 25.0, 37.0, -0.2),
        "right_shoulder_yaw_joint": entry(arm_5020, 25.0, 37.0, 0.0),
        "right_elbow_joint": entry(arm_5020, 25.0, 37.0, 0.6),
        "right_wrist_roll_joint": entry(arm_5020, 25.0, 37.0, 0.0),
        "right_wrist_pitch_joint": entry(arm_4010, 5.0, 22.0, 0.0),
        "right_wrist_yaw_joint": entry(arm_4010, 5.0, 22.0, 0.0),
    }

_UNITREE_G1_NOMINAL_SPECS = _g1_nominal_specs()

ROBOT_REGISTRY: dict[str, dict] = {
    "adam_v2": {
        "mjcf_path": ADAM_V2_MJCF,
        "joint_to_slot": ADAM_V2_JOINT_TO_SLOT,
        "tracked_bodies": ADAM_V2_TRACKED_BODIES,
        "nominal_specs": _ADAM_V2_NOMINAL_SPECS,
        "nominal_height": 1.65,  # PND Adam V2 standing height (m)
    },
    "unitree_g1": {
        "mjcf_path": UNITREE_G1_MJCF,
        "joint_to_slot": UNITREE_G1_JOINT_TO_SLOT,
        "tracked_bodies": UNITREE_G1_TRACKED_BODIES,
        "nominal_specs": _UNITREE_G1_NOMINAL_SPECS,
        "nominal_height": G1_REF_HEIGHT,
    },
}


@dataclass
class RobotMorphology:
    """Complete canonical morphology & 722-D dimensionless physical descriptor for a humanoid."""

    name: str
    mjcf_path: str
    native_joint_names: tuple[str, ...]
    tracked_body_names: tuple[str, ...]
    native_to_slot: tuple[int, ...]
    slot_to_native: tuple[int, ...]
    slot_mask: torch.Tensor  # (31,)
    default_q_native: torch.Tensor  # (J,)
    default_q_slot: torch.Tensor  # (31,)
    action_scale_native: torch.Tensor  # (J,)
    action_scale_slot: torch.Tensor  # (31,)
    q_lo_slot: torch.Tensor  # (31,)
    q_hi_slot: torch.Tensor  # (31,)
    kp_slot: torch.Tensor  # (31,)
    kd_slot: torch.Tensor  # (31,)
    torque_limit_slot: torch.Tensor  # (31,)
    vel_limit_slot: torch.Tensor  # (31,)
    armature_slot: torch.Tensor  # (31,)
    height: float
    mass: float
    length_scale: float  # r = height / G1_REF_HEIGHT
    kappa_slot: torch.Tensor  # (31, 23)
    kappa_global: torch.Tensor  # (9,)
    kappa: torch.Tensor  # (722,)

    @property
    def num_native_joints(self) -> int:
        return len(self.native_joint_names)

    def to(self, device: torch.device | str) -> RobotMorphology:
        return RobotMorphology(
            name=self.name,
            mjcf_path=self.mjcf_path,
            native_joint_names=self.native_joint_names,
            tracked_body_names=self.tracked_body_names,
            native_to_slot=self.native_to_slot,
            slot_to_native=self.slot_to_native,
            slot_mask=self.slot_mask.to(device),
            default_q_native=self.default_q_native.to(device),
            default_q_slot=self.default_q_slot.to(device),
            action_scale_native=self.action_scale_native.to(device),
            action_scale_slot=self.action_scale_slot.to(device),
            q_lo_slot=self.q_lo_slot.to(device),
            q_hi_slot=self.q_hi_slot.to(device),
            kp_slot=self.kp_slot.to(device),
            kd_slot=self.kd_slot.to(device),
            torque_limit_slot=self.torque_limit_slot.to(device),
            vel_limit_slot=self.vel_limit_slot.to(device),
            armature_slot=self.armature_slot.to(device),
            height=self.height,
            mass=self.mass,
            length_scale=self.length_scale,
            kappa_slot=self.kappa_slot.to(device),
            kappa_global=self.kappa_global.to(device),
            kappa=self.kappa.to(device),
        )


def _compute_subtree_masses(m: mujoco.MjModel, body_mass: np.ndarray) -> np.ndarray:
    sub = body_mass.copy()
    for b in range(m.nbody - 1, 0, -1):
        p = int(m.body_parentid[b])
        if p > 0:
            sub[p] += sub[b]
    return sub


def build_morphology(
    robot_name: str,
    device: torch.device | str = "cpu",
    spec_scales: Mapping[str, float | np.ndarray] | None = None,
    log_normal_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> RobotMorphology:
    """Build canonical 31-slot morphology & exact 722-D dimensionless descriptor kappa_r.

    Args:
        robot_name: "adam_v2" or "unitree_g1"
        device: target torch device
        spec_scales: optional dict with keys in {"kp", "kd", "torque", "vel", "armature", "mass"}
            (scalar or per-slot/per-body multiplicative scales for nominal-spec augmentation)
        log_normal_noise_std: optional log-normal tolerance noise on kappa_r (paper: 0.05 in pretrain, 0.0 at eval)
        rng: optional numpy Generator for reproducibility
    """
    if robot_name not in ROBOT_REGISTRY:
        raise ValueError(f"Unknown robot {robot_name!r}; expected one of {tuple(ROBOT_REGISTRY.keys())}")
    cfg = ROBOT_REGISTRY[robot_name]
    mjcf_path = cfg["mjcf_path"]
    if not os.path.exists(mjcf_path):
        raise FileNotFoundError(f"MJCF not found: {mjcf_path}")

    m = mujoco.MjModel.from_xml_path(mjcf_path)
    d = mujoco.MjData(m)
    joint_to_slot_name: dict[str, str] = cfg["joint_to_slot"]
    specs: dict[str, tuple[float, float, float, float, float, float, float]] = cfg["nominal_specs"]

    # Native joints in MJCF order (excluding freejoint)
    native_joint_names = tuple(
        m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    )
    J = len(native_joint_names)
    native_to_slot = tuple(SLOT_NAME_TO_IDX[joint_to_slot_name[n]] for n in native_joint_names)
    slot_to_native_list = [-1] * NUM_SLOTS
    for k, s in enumerate(native_to_slot):
        slot_to_native_list[s] = k
    slot_to_native = tuple(slot_to_native_list)

    # Set default joint pose in MuJoCo to read accurate default-pose joint positions
    jname_to_mj = {m.joint(i).name: i for i in range(m.njnt)}
    for n in native_joint_names:
        jid = jname_to_mj[n]
        qadr = int(m.jnt_qposadr[jid])
        d.qpos[qadr] = specs[n][5]
    mujoco.mj_forward(m, d)

    spec_scales = spec_scales or {}
    mass_scale = float(spec_scales.get("mass", 1.0))
    body_mass = m.body_mass.copy() * mass_scale
    total_mass = float(body_mass.sum())
    subtree_mass = _compute_subtree_masses(m, body_mass)

    height = float(cfg["nominal_height"])
    length_scale = height / G1_REF_HEIGHT
    t_scale = math.sqrt(height / GRAVITY)
    mgh = total_mass * GRAVITY * height

    slot_mask = np.zeros(NUM_SLOTS, dtype=np.float32)
    default_q_native = np.zeros(J, dtype=np.float32)
    default_q_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    action_scale_native = np.zeros(J, dtype=np.float32)
    action_scale_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    q_lo_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    q_hi_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    kp_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    kd_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    torque_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    vel_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    arm_slot = np.zeros(NUM_SLOTS, dtype=np.float32)
    kappa_slot = np.zeros((NUM_SLOTS, MORPH_SLOT_FEAT_DIM), dtype=np.float32)

    root_pos_0 = d.xpos[1].copy()

    def _get_scale(key: str, slot_idx: int) -> float:
        val = spec_scales.get(key, 1.0)
        if isinstance(val, (np.ndarray, list, tuple)):
            return float(val[slot_idx])
        return float(val)

    slot_anchors: dict[str, np.ndarray] = {}
    for k, n in enumerate(native_joint_names):
        s = native_to_slot[k]
        jid = jname_to_mj[n]
        bid = int(m.jnt_bodyid[jid])
        kp0, kd0, arm0, tau0, vel0, q0, ascale = specs[n]
        kp = kp0 * _get_scale("kp", s)
        kd = kd0 * _get_scale("kd", s)
        arm = arm0 * _get_scale("armature", s)
        tau = tau0 * _get_scale("torque", s)
        vel = vel0 * _get_scale("vel", s)

        q_lo, q_hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])
        axis = m.jnt_axis[jid].astype(np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
        anchor = d.xanchor[jid].copy()
        slot_anchors[SLOT_NAMES[s]] = anchor
        rel_pos = (anchor - root_pos_0) / height

        slot_mask[s] = 1.0
        default_q_native[k] = q0
        default_q_slot[s] = q0
        action_scale_native[k] = ascale
        action_scale_slot[s] = ascale
        q_lo_slot[s] = q_lo
        q_hi_slot[s] = q_hi
        kp_slot[s] = kp
        kd_slot[s] = kd
        torque_slot[s] = tau
        vel_slot[s] = vel
        arm_slot[s] = arm

        feat = np.zeros(MORPH_SLOT_FEAT_DIM, dtype=np.float32)
        feat[0] = 1.0
        feat[1 + SLOT_CHAIN_IDX[s]] = 1.0
        feat[7] = SLOT_CHAIN_DEPTH[s]
        feat[8:11] = axis.astype(np.float32)
        feat[11:14] = rel_pos.astype(np.float32)
        feat[14:17] = (q_lo, q_hi, q0)
        feat[17] = math.log(max(kp / mgh, 1e-8))
        feat[18] = math.log(max(tau / mgh, 1e-8))
        feat[19] = math.log(max(kd / (mgh * t_scale), 1e-8))
        feat[20] = math.log(max(arm / (total_mass * height * height), 1e-8))
        feat[21] = math.log(max(vel * t_scale, 1e-8))
        feat[22] = float(subtree_mass[bid] / total_mass)
        kappa_slot[s] = feat

    # 9 global body features (SPEC.md §3.1)
    def _dist(a: str, b: str) -> float:
        return float(np.linalg.norm(slot_anchors[a] - slot_anchors[b]))

    thigh = 0.5 * (_dist("left_hip_pitch", "left_knee") + _dist("right_hip_pitch", "right_knee"))
    shank = 0.5 * (_dist("left_knee", "left_ankle_pitch") + _dist("right_knee", "right_ankle_pitch"))
    upper_arm = 0.5 * (_dist("left_shoulder_pitch", "left_elbow") + _dist("right_shoulder_pitch", "right_elbow"))
    wrist_l = "left_wrist_yaw" if "left_wrist_yaw" in slot_anchors else "left_wrist_roll"
    wrist_r = "right_wrist_yaw" if "right_wrist_yaw" in slot_anchors else "right_wrist_roll"
    forearm = 0.5 * (_dist("left_elbow", wrist_l) + _dist("right_elbow", wrist_r))
    shoulder_mid = 0.5 * (slot_anchors["left_shoulder_pitch"] + slot_anchors["right_shoulder_pitch"])
    hip_mid = 0.5 * (slot_anchors["left_hip_pitch"] + slot_anchors["right_hip_pitch"])
    torso_len = float(np.linalg.norm(shoulder_mid - hip_mid))
    hip_width = _dist("left_hip_pitch", "right_hip_pitch")
    shoulder_width = _dist("left_shoulder_pitch", "right_shoulder_pitch")

    kappa_global = np.array(
        [
            math.log(height / G1_REF_HEIGHT),
            math.log(total_mass / G1_REF_MASS),
            thigh / height,
            shank / height,
            upper_arm / height,
            forearm / height,
            torso_len / height,
            hip_width / height,
            shoulder_width / height,
        ],
        dtype=np.float32,
    )

    # Optional 5% log-normal tolerance noise on positive/log physical dimensions during pretraining
    if log_normal_noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        # Additive noise on log features (17..21) and multiplicative exp(eps) on positive ratios (22, global 2..8)
        eps_log = gen.normal(0.0, log_normal_noise_std, size=(NUM_SLOTS, 5)).astype(np.float32)
        kappa_slot[:, 17:22] += eps_log * slot_mask[:, None]
        kappa_slot[:, 22] *= np.exp(gen.normal(0.0, log_normal_noise_std, size=(NUM_SLOTS,)).astype(np.float32))
        kappa_slot *= slot_mask[:, None]
        kappa_global[:2] += gen.normal(0.0, log_normal_noise_std, size=(2,)).astype(np.float32)
        kappa_global[2:] *= np.exp(gen.normal(0.0, log_normal_noise_std, size=(7,)).astype(np.float32))

    kappa = np.concatenate([kappa_slot.reshape(-1), kappa_global], axis=0)
    assert kappa.shape == (MORPH_DIM,), kappa.shape

    t = lambda arr: torch.tensor(arr, dtype=torch.float32, device=device)  # noqa: E731
    return RobotMorphology(
        name=robot_name,
        mjcf_path=mjcf_path,
        native_joint_names=native_joint_names,
        tracked_body_names=cfg["tracked_bodies"],
        native_to_slot=native_to_slot,
        slot_to_native=slot_to_native,
        slot_mask=t(slot_mask),
        default_q_native=t(default_q_native),
        default_q_slot=t(default_q_slot),
        action_scale_native=t(action_scale_native),
        action_scale_slot=t(action_scale_slot),
        q_lo_slot=t(q_lo_slot),
        q_hi_slot=t(q_hi_slot),
        kp_slot=t(kp_slot),
        kd_slot=t(kd_slot),
        torque_limit_slot=t(torque_slot),
        vel_limit_slot=t(vel_slot),
        armature_slot=t(arm_slot),
        height=height,
        mass=total_mass,
        length_scale=length_scale,
        kappa_slot=t(kappa_slot),
        kappa_global=t(kappa_global),
        kappa=t(kappa),
    )


def sample_randomized_morphology(
    robot_name: str,
    device: torch.device | str = "cpu",
    log_normal_noise_std: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[RobotMorphology, dict[str, np.ndarray | float]]:
    """Sample a randomized nominal-spec morphology per URA pretraining augmentation (SPEC.md §3.4)."""
    gen = rng if rng is not None else np.random.default_rng()
    scales: dict[str, np.ndarray | float] = {
        "kp": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "kd": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "torque": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "vel": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "armature": gen.uniform(0.5, 2.0, size=(NUM_SLOTS,)).astype(np.float32),
        "mass": float(gen.uniform(0.8, 1.2)),
    }
    morph = build_morphology(
        robot_name=robot_name,
        device=device,
        spec_scales=scales,
        log_normal_noise_std=log_normal_noise_std,
        rng=gen,
    )
    return morph, scales
