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
from dataclasses import dataclass, fields, replace
from typing import Mapping

import mujoco
import numpy as np
import torch

from .interfaces import (
    MORPH_DIM,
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

LEG_JOINTS = "hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll"
ARM_JOINTS = "shoulder_pitch shoulder_roll shoulder_yaw elbow"


def limb_names(joints, pattern="{side}_{name}_joint", sides=("left", "right")):
    """Expand an OEM's symmetric joint or body naming convention."""
    return tuple([pattern.format(side=side, name=name) for name in joints.split()] for side in sides)


def paired_joints(slots, limbs=None, *, right_first=False):
    """Bind canonical slots to native names, preserving the source actuator order."""
    left, right = limbs or limb_names(slots)
    pairs = (("left", left), ("right", right))
    if right_first:
        pairs = reversed(pairs)
    return {
        name: f"{side}_{slot}"
        for side, names in pairs
        for name, slot in zip(names, slots.split(), strict=True)
    }


def tracked_bodies(pelvis, torso, limbs):
    """Interleave shoulder, elbow, wrist, hip, knee and ankle in canonical order."""
    return (pelvis, torso, *(name for pair in zip(*limbs, strict=True) for name in pair))


# Adam orders its waist as roll, pitch, yaw. G1 follows the canonical order without the head.
ADAM_V2_JOINT_TO_SLOT = {
    **paired_joints(LEG_JOINTS, limb_names("hipPitch hipRoll hipYaw knee anklePitch ankleRoll", "{name}_{side}_joint")),
    "waistRoll_joint": "waist_roll",
    "waistPitch_joint": "waist_pitch",
    "waistYaw_joint": "waist_yaw",
    **paired_joints(ARM_JOINTS + " wrist_yaw",
                    limb_names("shoulderPitch shoulderRoll shoulderYaw elbow wristYaw", "{name}_{side}_joint")),
}
UNITREE_G1_JOINT_TO_SLOT = {f"{slot}_joint": slot for slot in SLOT_NAMES if not slot.startswith("head_")}

ADAM_V2_TRACKED_BODIES = tracked_bodies(
    "base_link", "waistYaw_link",
    limb_names("shoulderRoll elbow wristYaw hipRoll knee ankleRoll", "{name}_{side}_link"),
)
UNITREE_G1_TRACKED_BODIES = tracked_bodies(
    "pelvis", "torso_link",
    limb_names("shoulder_roll elbow wrist_yaw hip_roll knee ankle_roll", "{side}_{name}_link"),
)

def slot_group(slot):
    return slot.removeprefix("left_").removeprefix("right_")


def slot_parameters(joints, values):
    """Share bilateral constants. Explicit left/right entries take priority for asymmetric joints."""
    return {joint: values[slot if slot in values else slot_group(slot)] for joint, slot in joints.items()}


def _adam_pair(name, parameters):
    return {f"{name}_{side}_joint": parameters for side in ("left", "right")}


# Nominal actuator parameters: joint_name -> (kp, kd, armature, torque_limit, vel_limit, default_q, action_scale)
_ADAM_V2_NOMINAL_SPECS: dict[str, tuple[float, float, float, float, float, float, float]] = {
    **_adam_pair("hipPitch", (300.0, 8.0, 0.120, 315.0, 11.40, -0.22, 0.2625)),
    **_adam_pair("knee", (300.0, 8.0, 0.120, 340.0, 11.40, 0.42, 0.2625)),
    **_adam_pair("hipRoll", (350.0, 10.0, 0.475, 200.0, 8.10, 0.0, 0.1357142857142857)),
    **_adam_pair("hipYaw", (250.0, 6.0, 0.475, 180.0, 8.10, 0.0, 0.19)),
    **_adam_pair("anklePitch", (120.0, 3.5, 0.236, 82.0, 10.00, -0.20, 0.14583333333333334)),
    **_adam_pair("ankleRoll", (80.0, 2.5, 0.099, 36.0, 15.00, 0.0, 0.21875)),
    "waistRoll_joint": (250.0, 8.0, 0.245, 108.0, 9.05, 0.0, 0.086),
    "waistPitch_joint": (250.0, 8.0, 0.245, 108.0, 9.05, 0.0, 0.086),
    "waistYaw_joint": (250.0, 8.0, 0.245, 108.0, 9.05, 0.0, 0.086),
    **_adam_pair("shoulderPitch", (80.0, 4.0, 0.245, 86.0, 11.30, 0.0, 0.26875)),
    "shoulderRoll_left_joint": (80.0, 4.0, 0.245, 92.0, 10.60, 0.15, 0.26875),
    "shoulderRoll_right_joint": (80.0, 4.0, 0.245, 92.0, 10.60, -0.15, 0.26875),
    **_adam_pair("shoulderYaw", (80.0, 4.0, 0.245, 92.0, 10.60, 0.0, 0.26875)),
    **_adam_pair("elbow", (60.0, 3.0, 0.155, 76.0, 10.60, -0.30, 0.2625)),
    **_adam_pair("wristYaw", (50.0, 2.5, 0.155, 74.0, 10.60, 0.0, 0.15)),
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

    return slot_parameters(UNITREE_G1_JOINT_TO_SLOT, {
        "hip_pitch": entry(arm_7520_14, 88.0, 32.0, -0.312),
        "hip_roll": entry(arm_7520_22, 139.0, 20.0, 0.0),
        "hip_yaw": entry(arm_7520_14, 88.0, 32.0, 0.0),
        "knee": entry(arm_7520_22, 139.0, 20.0, 0.669),
        "ankle_pitch": entry(arm_ankle, 50.0, 37.0, -0.363),
        "ankle_roll": entry(arm_ankle, 50.0, 37.0, 0.0),
        "waist_yaw": entry(arm_7520_14, 88.0, 32.0, 0.0),
        "waist_roll": entry(arm_ankle, 50.0, 37.0, 0.0),
        "waist_pitch": entry(arm_ankle, 50.0, 37.0, 0.073),
        "shoulder_pitch": entry(arm_5020, 25.0, 37.0, 0.2),
        "left_shoulder_roll": entry(arm_5020, 25.0, 37.0, 0.2),
        "shoulder_yaw": entry(arm_5020, 25.0, 37.0, 0.0),
        "elbow": entry(arm_5020, 25.0, 37.0, 0.6),
        "wrist_roll": entry(arm_5020, 25.0, 37.0, 0.0),
        "wrist_pitch": entry(arm_4010, 5.0, 22.0, 0.0),
        "wrist_yaw": entry(arm_4010, 5.0, 22.0, 0.0),
        "right_shoulder_roll": entry(arm_5020, 25.0, 37.0, -0.2),
    })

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
        tensors = {f.name: value.to(device) for f in fields(self) if torch.is_tensor(value := getattr(self, f.name))}
        return replace(self, **tensors)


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
    return _from_spec(robot_name, ROBOT_REGISTRY[robot_name], device, spec_scales, log_normal_noise_std, rng)


def _body_proportions(model, data, names, anchors, height):
    """Seven length ratios, with tracked bodies as fallback for missing joint axes."""
    positions = {
        key: data.xpos[model.body(name).id]
        for key, name in zip(TRACKED_BODY_CANONICAL_NAMES, names, strict=True)
    }

    def endpoints(part, suffixes):
        def point(side):
            key = f"{side}_{part}"
            return next((anchors[key+s] for s in suffixes if key+s in anchors), positions[key])

        return point("left"), point("right")

    def distance(a, b):
        return float(np.linalg.norm(a-b))

    def mean_length(a, b):
        return (distance(a[0], b[0]) + distance(a[1], b[1])) * 0.5

    flexion = ("_pitch", "_roll")
    hip = endpoints("hip", flexion)
    knee = endpoints("knee", ("",))
    ankle = endpoints("ankle", flexion)
    shoulder = endpoints("shoulder", flexion)
    elbow = endpoints("elbow", ("",))
    wrist = endpoints("wrist", ("_yaw", "_roll", "_pitch"))
    upper_arm = mean_length(shoulder, elbow)
    forearm = mean_length(elbow, wrist)
    if forearm < 1e-3:  # Some small robots use their elbow body as a wrist marker.
        forearm = 0.85 * max(upper_arm, 0.10 * height)
    torso = distance(0.5 * (shoulder[0]+shoulder[1]), 0.5 * (hip[0]+hip[1]))
    lengths = mean_length(hip, knee), mean_length(knee, ankle), upper_arm, forearm, torso, distance(*hip), distance(*shoulder)
    return [value / height for value in lengths]


def _from_spec(robot_name, cfg, device, spec_scales, log_normal_noise_std, rng):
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
    if len(set(native_to_slot)) != J:
        raise ValueError(f"{robot_name}: multiple joints assigned to the same canonical slot")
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
    total_mass = max(float(body_mass.sum()), 1e-3)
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

    lengths = _body_proportions(m, d, cfg["tracked_bodies"], slot_anchors, height)
    kappa_global = np.array([math.log(height/G1_REF_HEIGHT), math.log(total_mass/G1_REF_MASS), *lengths],
                            dtype=np.float32)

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
    return _sample_spec(build_morphology, robot_name, device, log_normal_noise_std, rng)


def _sample_spec(builder, name, device, noise, rng):
    gen = rng if rng is not None else np.random.default_rng()
    scales = {key: gen.uniform(0.7, 1.3, NUM_SLOTS).astype(np.float32) for key in ("kp", "kd", "torque", "vel")}
    scales["armature"] = gen.uniform(0.5, 2.0, NUM_SLOTS).astype(np.float32)
    scales["mass"] = float(gen.uniform(0.8, 1.2))
    return builder(name, device, scales, noise, gen), scales
