"""Harvest and canonicalize real open-source commercial humanoid MJCFs into robot_zoo/commercial/.

All processing runs purely on CPU (no GPU usage). Each commercial robot is:
1. Loaded via mujoco.MjSpec from local assets or cloned open-source repos.
2. Cleaned of embedded ground planes, extra non-31-slot finger/dummy joints, and gripper equalities.
3. Canonicalized so every active hinge joint maps 1-to-1 to the 31 canonical URA slots,
   with world-frame axis sign aligned to canonical (+X roll, +Y pitch, +Z yaw), finite joint limits,
   valid foot/body collision geoms, absolute mesh paths, and matched motor actuators.
4. Verified with MuJoCo MjModel.from_xml_path + 50-step standing PD rollout on flat ground.

Note: adam_v2 and unitree_g1 preserve their EXACT original MJCF paths and nominal specs from
ura/morphology.py so existing ura-core training pipelines remain 100% bit-identical.
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

URA_ROOT = "/root/URA-repro"
if URA_ROOT not in sys.path:
    sys.path.insert(0, URA_ROOT)

from ura.interfaces import SLOT_NAME_TO_IDX, SLOT_NAMES, TRACKED_BODY_CANONICAL_NAMES
from ura.morphology import (
    ADAM_V2_JOINT_TO_SLOT,
    ADAM_V2_MJCF,
    ADAM_V2_TRACKED_BODIES,
    G1_REF_HEIGHT,
    G1_REF_MASS,
    GRAVITY,
    ROBOT_REGISTRY as BASE_ROBOT_REGISTRY,
    UNITREE_G1_JOINT_TO_SLOT,
    UNITREE_G1_MJCF,
    UNITREE_G1_TRACKED_BODIES,
)

ZOO_DATA_ROOT = Path("/root/autodl-tmp/URA-repro-data/robot_zoo")
SOURCES_ROOT = ZOO_DATA_ROOT / "sources"
COMMERCIAL_DIR = ZOO_DATA_ROOT / "commercial"
COMMERCIAL_MANIFEST = COMMERCIAL_DIR / "commercial_manifest.json"


# Canonical world axis direction for each of the 31 slots (robot facing +X, left +Y, up +Z)
SLOT_CANONICAL_AXIS: dict[str, tuple[float, float, float]] = {
    "left_hip_pitch": (0.0, 1.0, 0.0),
    "left_hip_roll": (1.0, 0.0, 0.0),
    "left_hip_yaw": (0.0, 0.0, 1.0),
    "left_knee": (0.0, 1.0, 0.0),
    "left_ankle_pitch": (0.0, 1.0, 0.0),
    "left_ankle_roll": (1.0, 0.0, 0.0),
    "right_hip_pitch": (0.0, 1.0, 0.0),
    "right_hip_roll": (1.0, 0.0, 0.0),
    "right_hip_yaw": (0.0, 0.0, 1.0),
    "right_knee": (0.0, 1.0, 0.0),
    "right_ankle_pitch": (0.0, 1.0, 0.0),
    "right_ankle_roll": (1.0, 0.0, 0.0),
    "waist_yaw": (0.0, 0.0, 1.0),
    "waist_roll": (1.0, 0.0, 0.0),
    "waist_pitch": (0.0, 1.0, 0.0),
    "head_yaw": (0.0, 0.0, 1.0),
    "head_pitch": (0.0, 1.0, 0.0),
    "left_shoulder_pitch": (0.0, 1.0, 0.0),
    "left_shoulder_roll": (1.0, 0.0, 0.0),
    "left_shoulder_yaw": (0.0, 0.0, 1.0),
    "left_elbow": (0.0, 1.0, 0.0),
    "left_wrist_roll": (1.0, 0.0, 0.0),
    "left_wrist_pitch": (0.0, 1.0, 0.0),
    "left_wrist_yaw": (0.0, 0.0, 1.0),
    "right_shoulder_pitch": (0.0, 1.0, 0.0),
    "right_shoulder_roll": (1.0, 0.0, 0.0),
    "right_shoulder_yaw": (0.0, 0.0, 1.0),
    "right_elbow": (0.0, 1.0, 0.0),
    "right_wrist_roll": (1.0, 0.0, 0.0),
    "right_wrist_pitch": (0.0, 1.0, 0.0),
    "right_wrist_yaw": (0.0, 0.0, 1.0),
}

DEFAULT_SLOT_LIMITS: dict[str, tuple[float, float]] = {
    "left_hip_pitch": (-2.0, 1.6),
    "left_hip_roll": (-0.5, 1.5),
    "left_hip_yaw": (-1.0, 1.0),
    "left_knee": (0.0, 2.3),
    "left_ankle_pitch": (-0.9, 0.6),
    "left_ankle_roll": (-0.4, 0.4),
    "right_hip_pitch": (-2.0, 1.6),
    "right_hip_roll": (-1.5, 0.5),
    "right_hip_yaw": (-1.0, 1.0),
    "right_knee": (0.0, 2.3),
    "right_ankle_pitch": (-0.9, 0.6),
    "right_ankle_roll": (-0.4, 0.4),
    "waist_yaw": (-1.5, 1.5),
    "waist_roll": (-0.5, 0.5),
    "waist_pitch": (-0.5, 0.8),
    "head_yaw": (-1.4, 1.4),
    "head_pitch": (-0.6, 0.6),
    "left_shoulder_pitch": (-2.6, 2.0),
    "left_shoulder_roll": (-0.4, 2.4),
    "left_shoulder_yaw": (-2.2, 2.2),
    "left_elbow": (-2.2, 0.4),
    "left_wrist_roll": (-1.8, 1.8),
    "left_wrist_pitch": (-1.2, 1.2),
    "left_wrist_yaw": (-2.2, 2.2),
    "right_shoulder_pitch": (-2.6, 2.0),
    "right_shoulder_roll": (-2.4, 0.4),
    "right_shoulder_yaw": (-2.2, 2.2),
    "right_elbow": (-2.2, 0.4),
    "right_wrist_roll": (-1.8, 1.8),
    "right_wrist_pitch": (-1.2, 1.2),
    "right_wrist_yaw": (-2.2, 2.2),
}

# Dimensionless actuator templates per slot (calibrated to G1/Adam V2 physics at m*g*h scale):
# slot_group -> (kp_mgh_ratio, tau_mgh_ratio, vel_froude, arm_mh2_ratio, default_q_canonical)
_ACTUATOR_GROUP_PARAMS: dict[str, tuple[float, float, float, float, float]] = {
    "hip_pitch": (0.45, 0.30, 8.0, 0.00035, -0.20),
    "hip_roll": (0.45, 0.28, 7.0, 0.00040, 0.0),
    "hip_yaw": (0.35, 0.22, 8.0, 0.00030, 0.0),
    "knee": (0.50, 0.35, 7.5, 0.00040, 0.40),
    "ankle_pitch": (0.20, 0.14, 9.0, 0.00020, -0.20),
    "ankle_roll": (0.14, 0.09, 10.0, 0.00015, 0.0),
    "waist_yaw": (0.32, 0.20, 8.0, 0.00030, 0.0),
    "waist_roll": (0.32, 0.20, 8.0, 0.00030, 0.0),
    "waist_pitch": (0.32, 0.20, 8.0, 0.00030, 0.0),
    "head_yaw": (0.06, 0.04, 10.0, 0.00006, 0.0),
    "head_pitch": (0.06, 0.04, 10.0, 0.00006, 0.0),
    "shoulder_pitch": (0.14, 0.10, 9.5, 0.00015, 0.05),
    "shoulder_roll": (0.14, 0.10, 9.5, 0.00015, 0.15),
    "shoulder_yaw": (0.12, 0.08, 9.5, 0.00012, 0.0),
    "elbow": (0.12, 0.08, 9.5, 0.00012, 0.0),
    "wrist_roll": (0.07, 0.05, 10.0, 0.00008, 0.0),
    "wrist_pitch": (0.05, 0.03, 10.0, 0.00006, 0.0),
    "wrist_yaw": (0.06, 0.04, 10.0, 0.00007, 0.0),
}


def _slot_to_group(slot_name: str) -> str:
    for prefix in ("left_", "right_"):
        if slot_name.startswith(prefix):
            return slot_name[len(prefix) :]
    return slot_name


def compute_nominal_specs_for_slot(
    slot_name: str,
    mass: float,
    height: float,
    q_lo: float,
    q_hi: float,
    default_q_override: float | None = None,
    kp_mult: float = 1.0,
    kd_mult: float = 1.0,
    tau_mult: float = 1.0,
    arm_mult: float = 1.0,
    vel_mult: float = 1.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute physically consistent (kp, kd, arm, tau, vel, q0, action_scale) via m*g*h Froude scaling."""
    grp = _slot_to_group(slot_name)
    kp_r, tau_r, vel_f, arm_r, q0_def = _ACTUATOR_GROUP_PARAMS[grp]
    if slot_name == "right_shoulder_roll":
        q0_def = -q0_def
    q0 = float(default_q_override) if default_q_override is not None else float(q0_def)
    span = max(q_hi - q_lo, 1e-3)
    margin = min(0.05, 0.1 * span)
    if q_hi > q_lo:
        q0 = float(np.clip(q0, q_lo + margin, q_hi - margin))

    mgh = max(mass * GRAVITY * height, 1.0)
    t_scale = math.sqrt(max(height, 0.25) / GRAVITY)
    kp = max(kp_r * mgh * kp_mult, 2.0)
    tau = max(tau_r * mgh * tau_mult, 1.0)
    arm = max(arm_r * mass * height * height * arm_mult, 1e-4)
    kd = max(0.08 * kp * t_scale * kd_mult, 0.15)
    vel = max((vel_f / t_scale) * vel_mult, 4.0)
    ascale = float(np.clip(0.25 * tau / kp, 0.05, 0.40))
    return (float(kp), float(kd), float(arm), float(tau), float(vel), float(q0), float(ascale))


COMMERCIAL_SPECS: list[dict[str, Any]] = [
    # 1. PNDbotics Adam V2 (25 DoF) - exact original
    {
        "robot_id": "adam_v2",
        "oem": "PNDbotics",
        "model_name": "Adam V2 (25-DoF)",
        "split": "train",
        "preserve_original": True,
        "src_xml": ADAM_V2_MJCF,
        "nominal_height": 1.65,
        "joint_to_slot": ADAM_V2_JOINT_TO_SLOT,
        "tracked_bodies": ADAM_V2_TRACKED_BODIES,
    },
    # 2. Unitree G1 (29 DoF) - exact original
    {
        "robot_id": "unitree_g1",
        "oem": "Unitree Robotics",
        "model_name": "G1 (29-DoF)",
        "split": "train",
        "preserve_original": True,
        "src_xml": UNITREE_G1_MJCF,
        "nominal_height": G1_REF_HEIGHT,
        "joint_to_slot": UNITREE_G1_JOINT_TO_SLOT,
        "tracked_bodies": UNITREE_G1_TRACKED_BODIES,
    },
    # 3. PNDbotics Adam SP (29 DoF)
    {
        "robot_id": "pndbotics_adam_sp",
        "oem": "PNDbotics",
        "model_name": "Adam SP (29-DoF)",
        "split": "train",
        "src_xml": "/root/wmrl_rua_ws/assets/adam_sp_29dof_raw/xml/adam_sp.xml",
        "nominal_height": 1.68,
        "joint_to_slot": {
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
            "waist_roll_joint": "waist_roll",
            "waist_pitch_joint": "waist_pitch",
            "waist_yaw_joint": "waist_yaw",
            "left_shoulder_pitch_joint": "left_shoulder_pitch",
            "left_shoulder_roll_joint": "left_shoulder_roll",
            "left_shoulder_yaw_joint": "left_shoulder_yaw",
            "left_elbow_joint": "left_elbow",
            "left_wrist_yaw_joint": "left_wrist_yaw",
            "left_wrist_pitch_joint": "left_wrist_pitch",
            "left_wrist_roll_joint": "left_wrist_roll",
            "right_shoulder_pitch_joint": "right_shoulder_pitch",
            "right_shoulder_roll_joint": "right_shoulder_roll",
            "right_shoulder_yaw_joint": "right_shoulder_yaw",
            "right_elbow_joint": "right_elbow",
            "right_wrist_yaw_joint": "right_wrist_yaw",
            "right_wrist_pitch_joint": "right_wrist_pitch",
            "right_wrist_roll_joint": "right_wrist_roll",
        },
        "tracked_bodies": (
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "right_shoulder_roll_link",
            "left_elbow_link", "right_elbow_link",
            "left_wrist_roll_link", "right_wrist_roll_link",
            "left_hip_roll_link", "right_hip_roll_link",
            "left_knee_link", "right_knee_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        ),
    },
    # 4. PNDbotics Adam Lite (25 DoF)
    {
        "robot_id": "pndbotics_adam_lite",
        "oem": "PNDbotics",
        "model_name": "Adam Lite (25-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/pndbotics_adam_lite/adam_lite.xml"),
        "nominal_height": 1.65,
        "joint_to_slot": {
            "hipPitch_Left": "left_hip_pitch",
            "hipRoll_Left": "left_hip_roll",
            "hipYaw_Left": "left_hip_yaw",
            "kneePitch_Left": "left_knee",
            "anklePitch_Left": "left_ankle_pitch",
            "ankleRoll_Left": "left_ankle_roll",
            "hipPitch_Right": "right_hip_pitch",
            "hipRoll_Right": "right_hip_roll",
            "hipYaw_Right": "right_hip_yaw",
            "kneePitch_Right": "right_knee",
            "anklePitch_Right": "right_ankle_pitch",
            "ankleRoll_Right": "right_ankle_roll",
            "waistRoll": "waist_roll",
            "waistPitch": "waist_pitch",
            "waistYaw": "waist_yaw",
            "shoulderPitch_Left": "left_shoulder_pitch",
            "shoulderRoll_Left": "left_shoulder_roll",
            "shoulderYaw_Left": "left_shoulder_yaw",
            "elbow_Left": "left_elbow",
            "wristYaw_Left": "left_wrist_yaw",
            "shoulderPitch_Right": "right_shoulder_pitch",
            "shoulderRoll_Right": "right_shoulder_roll",
            "shoulderYaw_Right": "right_shoulder_yaw",
            "elbow_Right": "right_elbow",
            "wristYaw_Right": "right_wrist_yaw",
        },
        "tracked_bodies": (
            "pelvis", "torso",
            "shoulderRollLeft", "shoulderRollRight",
            "elbowLeft", "elbowRight",
            "wristYawLeft", "wristYawRight",
            "hipRollLeft", "hipRollRight",
            "shinLeft", "shinRight",
            "toeLeft", "toeRight",
        ),
    },
    # 5. EngineAI PM01 (24 DoF)
    {
        "robot_id": "engineai_pm01",
        "oem": "EngineAI",
        "model_name": "PM01 (24-DoF)",
        "split": "train",
        "src_xml": "/root/MotiForgeAssets/robots/engineai_pm01/pm.xml",
        "nominal_height": 1.38,
        "joint_to_slot": {
            "J00_HIP_PITCH_L": "left_hip_pitch",
            "J01_HIP_ROLL_L": "left_hip_roll",
            "J02_HIP_YAW_L": "left_hip_yaw",
            "J03_KNEE_PITCH_L": "left_knee",
            "J04_ANKLE_PITCH_L": "left_ankle_pitch",
            "J05_ANKLE_ROLL_L": "left_ankle_roll",
            "J06_HIP_PITCH_R": "right_hip_pitch",
            "J07_HIP_ROLL_R": "right_hip_roll",
            "J08_HIP_YAW_R": "right_hip_yaw",
            "J09_KNEE_PITCH_R": "right_knee",
            "J10_ANKLE_PITCH_R": "right_ankle_pitch",
            "J11_ANKLE_ROLL_R": "right_ankle_roll",
            "J12_WAIST_YAW": "waist_yaw",
            "J13_SHOULDER_PITCH_L": "left_shoulder_pitch",
            "J14_SHOULDER_ROLL_L": "left_shoulder_roll",
            "J15_SHOULDER_YAW_L": "left_shoulder_yaw",
            "J16_ELBOW_PITCH_L": "left_elbow",
            "J17_ELBOW_YAW_L": "left_wrist_yaw",
            "J18_SHOULDER_PITCH_R": "right_shoulder_pitch",
            "J19_SHOULDER_ROLL_R": "right_shoulder_roll",
            "J20_SHOULDER_YAW_R": "right_shoulder_yaw",
            "J21_ELBOW_PITCH_R": "right_elbow",
            "J22_ELBOW_YAW_R": "right_wrist_yaw",
            "J23_HEAD_YAW": "head_yaw",
        },
        "tracked_bodies": (
            "LINK_BASE", "LINK_TORSO_YAW",
            "LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R",
            "LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R",
            "LINK_HAND_L", "LINK_HAND_R",
            "LINK_HIP_ROLL_L", "LINK_HIP_ROLL_R",
            "LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R",
            "LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R",
        ),
    },
    # 6. EngineAI T800 (25 DoF)
    {
        "robot_id": "engineai_t800",
        "oem": "EngineAI",
        "model_name": "T800 (25-DoF)",
        "split": "train",
        "src_xml": "/root/MotiForgeAssets/robots/engineai_t800/xml/serial_t800.xml",
        "nominal_height": 1.78,
        "joint_to_slot": {
            "J00_HIP_PITCH_L": "left_hip_pitch",
            "J01_HIP_ROLL_L": "left_hip_roll",
            "J02_HIP_YAW_L": "left_hip_yaw",
            "J03_KNEE_PITCH_L": "left_knee",
            "J04_ANKLE_PITCH_L": "left_ankle_pitch",
            "J05_ANKLE_ROLL_L": "left_ankle_roll",
            "J06_HIP_PITCH_R": "right_hip_pitch",
            "J07_HIP_ROLL_R": "right_hip_roll",
            "J08_HIP_YAW_R": "right_hip_yaw",
            "J09_KNEE_PITCH_R": "right_knee",
            "J10_ANKLE_PITCH_R": "right_ankle_pitch",
            "J11_ANKLE_ROLL_R": "right_ankle_roll",
            "J12_TORSO_YAW": "waist_yaw",
            "J13_SHOULDER_PITCH_L": "left_shoulder_pitch",
            "J14_SHOULDER_ROLL_L": "left_shoulder_roll",
            "J15_SHOULDER_YAW_L": "left_shoulder_yaw",
            "J16_ELBOW_PITCH_L": "left_elbow",
            "J17_ELBOW_YAW_L": "left_wrist_yaw",
            "J18_SHOULDER_PITCH_R": "right_shoulder_pitch",
            "J19_SHOULDER_ROLL_R": "right_shoulder_roll",
            "J20_SHOULDER_YAW_R": "right_shoulder_yaw",
            "J21_ELBOW_PITCH_R": "right_elbow",
            "J22_ELBOW_YAW_R": "right_wrist_yaw",
            "J23_HEAD_PITCH": "head_pitch",
            "J24_HEAD_YAW": "head_yaw",
        },
        "tracked_bodies": (
            "LINK_BASE", "LINK_WAIST_YAW",
            "LINK_SHOULDER_ROLL_L", "LINK_SHOULDER_ROLL_R",
            "LINK_ELBOW_PITCH_L", "LINK_ELBOW_PITCH_R",
            "LINK_WRIST_END_L", "LINK_WRIST_END_R",
            "LINK_HIP_ROLL_L", "LINK_HIP_ROLL_R",
            "LINK_KNEE_PITCH_L", "LINK_KNEE_PITCH_R",
            "LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R",
        ),
    },
    # 7. Unitree H1 (19 DoF)
    {
        "robot_id": "unitree_h1",
        "oem": "Unitree Robotics",
        "model_name": "H1 (19-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/unitree_h1/h1.xml"),
        "nominal_height": 1.80,
        "joint_to_slot": {
            "left_hip_yaw": "left_hip_yaw",
            "left_hip_roll": "left_hip_roll",
            "left_hip_pitch": "left_hip_pitch",
            "left_knee": "left_knee",
            "left_ankle": "left_ankle_pitch",
            "right_hip_yaw": "right_hip_yaw",
            "right_hip_roll": "right_hip_roll",
            "right_hip_pitch": "right_hip_pitch",
            "right_knee": "right_knee",
            "right_ankle": "right_ankle_pitch",
            "torso": "waist_yaw",
            "left_shoulder_pitch": "left_shoulder_pitch",
            "left_shoulder_roll": "left_shoulder_roll",
            "left_shoulder_yaw": "left_shoulder_yaw",
            "left_elbow": "left_elbow",
            "right_shoulder_pitch": "right_shoulder_pitch",
            "right_shoulder_roll": "right_shoulder_roll",
            "right_shoulder_yaw": "right_shoulder_yaw",
            "right_elbow": "right_elbow",
        },
        "tracked_bodies": (
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "right_shoulder_roll_link",
            "left_elbow_link", "right_elbow_link",
            "left_elbow_link", "right_elbow_link",
            "left_hip_roll_link", "right_hip_roll_link",
            "left_knee_link", "right_knee_link",
            "left_ankle_link", "right_ankle_link",
        ),
        "default_q_overrides": {"left_elbow": 0.50, "right_elbow": 0.50},
    },
    # 8. Unitree H1-2 (27 DoF)
    {
        "robot_id": "unitree_h1_2",
        "oem": "Unitree Robotics",
        "model_name": "H1-2 (27-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "unitree_mujoco/unitree_robots/h1_2/h1_2_handless.xml"),
        "nominal_height": 1.78,
        "joint_to_slot": {
            "left_hip_yaw_joint": "left_hip_yaw",
            "left_hip_pitch_joint": "left_hip_pitch",
            "left_hip_roll_joint": "left_hip_roll",
            "left_knee_joint": "left_knee",
            "left_ankle_pitch_joint": "left_ankle_pitch",
            "left_ankle_roll_joint": "left_ankle_roll",
            "right_hip_yaw_joint": "right_hip_yaw",
            "right_hip_pitch_joint": "right_hip_pitch",
            "right_hip_roll_joint": "right_hip_roll",
            "right_knee_joint": "right_knee",
            "right_ankle_pitch_joint": "right_ankle_pitch",
            "right_ankle_roll_joint": "right_ankle_roll",
            "torso_joint": "waist_yaw",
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
        },
        "tracked_bodies": (
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "right_shoulder_roll_link",
            "left_elbow_link", "right_elbow_link",
            "left_wrist_yaw_link", "right_wrist_yaw_link",
            "left_hip_roll_link", "right_hip_roll_link",
            "left_knee_link", "right_knee_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        ),
        "default_q_overrides": {"left_elbow": 0.50, "right_elbow": 0.50},
    },
    # 9. Unitree H2 (31 DoF)
    {
        "robot_id": "unitree_h2",
        "oem": "Unitree Robotics",
        "model_name": "H2 (31-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "unitree_mujoco/unitree_robots/h2/h2_mujoco.xml"),
        "nominal_height": 1.80,
        "joint_to_slot": {
            "left_hip_pitch_joint": "left_hip_pitch",
            "left_hip_roll_joint": "left_hip_roll",
            "left_hip_yaw_joint": "left_hip_yaw",
            "left_knee_joint": "left_knee",
            "left_ankle_roll_joint": "left_ankle_roll",
            "left_ankle_pitch_joint": "left_ankle_pitch",
            "right_hip_pitch_joint": "right_hip_pitch",
            "right_hip_roll_joint": "right_hip_roll",
            "right_hip_yaw_joint": "right_hip_yaw",
            "right_knee_joint": "right_knee",
            "right_ankle_roll_joint": "right_ankle_roll",
            "right_ankle_pitch_joint": "right_ankle_pitch",
            "waist_yaw_joint": "waist_yaw",
            "waist_roll_joint": "waist_roll",
            "waist_pitch_joint": "waist_pitch",
            "head_pitch_joint": "head_pitch",
            "head_yaw_joint": "head_yaw",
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
        },
        "tracked_bodies": (
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "right_shoulder_roll_link",
            "left_elbow_link", "right_elbow_link",
            "left_wrist_yaw_link", "right_wrist_yaw_link",
            "left_hip_roll_link", "right_hip_roll_link",
            "left_knee_link", "right_knee_link",
            "left_ankle_pitch_link", "right_ankle_pitch_link",
        ),
        "default_q_overrides": {"left_elbow": 0.50, "right_elbow": 0.50},
    },
    # 10. Unitree R1 (24 DoF after removing 5 dummy z=20m bodies)
    {
        "robot_id": "unitree_r1",
        "oem": "Unitree Robotics",
        "model_name": "R1 (24-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "unitree_mujoco/unitree_robots/r1/R1_C++.xml"),
        "nominal_height": 1.21,
        "drop_bodies": (
            "waist_pitch",
            "left_wrist_pitch",
            "left_wrist_yaw",
            "right_wrist_pitch",
            "right_wrist_yaw",
        ),
        "joint_to_slot": {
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
            "waist_roll_joint": "waist_roll",
            "waist_yaw_joint": "waist_yaw",
            "left_shoulder_pitch_joint": "left_shoulder_pitch",
            "left_shoulder_roll_joint": "left_shoulder_roll",
            "left_shoulder_yaw_joint": "left_shoulder_yaw",
            "left_elbow_joint": "left_elbow",
            "left_wrist_roll_joint": "left_wrist_roll",
            "right_shoulder_pitch_joint": "right_shoulder_pitch",
            "right_shoulder_roll_joint": "right_shoulder_roll",
            "right_shoulder_yaw_joint": "right_shoulder_yaw",
            "right_elbow_joint": "right_elbow",
            "right_wrist_roll_joint": "right_wrist_roll",
        },
        "tracked_bodies": (
            "pelvis", "torso_link",
            "left_shoulder_roll_link", "right_shoulder_roll_link",
            "left_elbow_link", "right_elbow_link",
            "left_wrist_roll_link", "right_wrist_roll_link",
            "left_hip_roll_link", "right_hip_roll_link",
            "left_knee_link", "right_knee_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        ),
        "default_q_overrides": {"left_elbow": 0.50, "right_elbow": 0.50},
    },
    # 11. Booster T1 (23 DoF)
    {
        "robot_id": "booster_t1",
        "oem": "Booster Robotics",
        "model_name": "T1 (23-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/booster_t1/t1.xml"),
        "nominal_height": 1.18,
        "skip_axis_flip_slots": ("left_shoulder_yaw", "right_shoulder_yaw", "left_elbow", "right_elbow"),
        "joint_to_slot": {
            "AAHead_yaw": "head_yaw",
            "Head_pitch": "head_pitch",
            "Left_Shoulder_Pitch": "left_shoulder_pitch",
            "Left_Shoulder_Roll": "left_shoulder_roll",
            "Left_Elbow_Pitch": "left_shoulder_yaw",
            "Left_Elbow_Yaw": "left_elbow",
            "Right_Shoulder_Pitch": "right_shoulder_pitch",
            "Right_Shoulder_Roll": "right_shoulder_roll",
            "Right_Elbow_Pitch": "right_shoulder_yaw",
            "Right_Elbow_Yaw": "right_elbow",
            "Waist": "waist_yaw",
            "Left_Hip_Pitch": "left_hip_pitch",
            "Left_Hip_Roll": "left_hip_roll",
            "Left_Hip_Yaw": "left_hip_yaw",
            "Left_Knee_Pitch": "left_knee",
            "Left_Ankle_Pitch": "left_ankle_pitch",
            "Left_Ankle_Roll": "left_ankle_roll",
            "Right_Hip_Pitch": "right_hip_pitch",
            "Right_Hip_Roll": "right_hip_roll",
            "Right_Hip_Yaw": "right_hip_yaw",
            "Right_Knee_Pitch": "right_knee",
            "Right_Ankle_Pitch": "right_ankle_pitch",
            "Right_Ankle_Roll": "right_ankle_roll",
        },
        "tracked_bodies": (
            "Waist", "Trunk",
            "AL2", "AR2",
            "AL3", "AR3",
            "left_hand_link", "right_hand_link",
            "Hip_Roll_Left", "Hip_Roll_Right",
            "Shank_Left", "Shank_Right",
            "left_foot_link", "right_foot_link",
        ),
        "default_q_overrides": {"left_shoulder_roll": -1.25, "right_shoulder_roll": 1.25, "left_elbow": -0.35, "right_elbow": 0.35},
    },
    # 12. Booster T1 27-DoF (w/ wrists)
    {
        "robot_id": "booster_t1_27dof",
        "oem": "Booster Robotics",
        "model_name": "T1 Wrists (27-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/booster_t1_29dof/t1_mocap.xml"),
        "nominal_height": 1.18,
        "skip_axis_flip_slots": ("left_shoulder_yaw", "right_shoulder_yaw", "left_elbow", "right_elbow"),
        "joint_to_slot": {
            "Left_Shoulder_Pitch": "left_shoulder_pitch",
            "Left_Shoulder_Roll": "left_shoulder_roll",
            "Left_Elbow_Pitch": "left_shoulder_yaw",
            "Left_Elbow_Yaw": "left_elbow",
            "Left_Wrist_Pitch": "left_wrist_pitch",
            "Left_Wrist_Yaw": "left_wrist_yaw",
            "Left_Hand_Roll": "left_wrist_roll",
            "Right_Shoulder_Pitch": "right_shoulder_pitch",
            "Right_Shoulder_Roll": "right_shoulder_roll",
            "Right_Elbow_Pitch": "right_shoulder_yaw",
            "Right_Elbow_Yaw": "right_elbow",
            "Right_Wrist_Pitch": "right_wrist_pitch",
            "Right_Wrist_Yaw": "right_wrist_yaw",
            "Right_Hand_Roll": "right_wrist_roll",
            "Waist": "waist_yaw",
            "Left_Hip_Pitch": "left_hip_pitch",
            "Left_Hip_Roll": "left_hip_roll",
            "Left_Hip_Yaw": "left_hip_yaw",
            "Left_Knee_Pitch": "left_knee",
            "Left_Ankle_Pitch": "left_ankle_pitch",
            "Left_Ankle_Roll": "left_ankle_roll",
            "Right_Hip_Pitch": "right_hip_pitch",
            "Right_Hip_Roll": "right_hip_roll",
            "Right_Hip_Yaw": "right_hip_yaw",
            "Right_Knee_Pitch": "right_knee",
            "Right_Ankle_Pitch": "right_ankle_pitch",
            "Right_Ankle_Roll": "right_ankle_roll",
        },
        "tracked_bodies": (
            "Waist", "Trunk",
            "AL2", "AR2",
            "AL4", "AR4",
            "left_hand_link", "right_hand_link",
            "Hip_Roll_Left", "Hip_Roll_Right",
            "Shank_Left", "Shank_Right",
            "left_foot_link", "right_foot_link",
        ),
        "default_q_overrides": {"left_shoulder_roll": -1.25, "right_shoulder_roll": 1.25, "left_elbow": -0.35, "right_elbow": 0.35},
    },
    # 13. Booster K1 (22 DoF)
    {
        "robot_id": "booster_k1",
        "oem": "Booster Robotics",
        "model_name": "K1 (22-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/booster_k1/K1_serial.xml"),
        "nominal_height": 0.95,
        "skip_axis_flip_slots": ("left_shoulder_yaw", "right_shoulder_yaw", "left_elbow", "right_elbow"),
        "joint_to_slot": {
            "AAHead_yaw": "head_yaw",
            "Head_pitch": "head_pitch",
            "ALeft_Shoulder_Pitch": "left_shoulder_pitch",
            "Left_Shoulder_Roll": "left_shoulder_roll",
            "Left_Elbow_Pitch": "left_shoulder_yaw",
            "Left_Elbow_Yaw": "left_elbow",
            "ARight_Shoulder_Pitch": "right_shoulder_pitch",
            "Right_Shoulder_Roll": "right_shoulder_roll",
            "Right_Elbow_Pitch": "right_shoulder_yaw",
            "Right_Elbow_Yaw": "right_elbow",
            "Left_Hip_Pitch": "left_hip_pitch",
            "Left_Hip_Roll": "left_hip_roll",
            "Left_Hip_Yaw": "left_hip_yaw",
            "Left_Knee_Pitch": "left_knee",
            "Left_Ankle_Pitch": "left_ankle_pitch",
            "Left_Ankle_Roll": "left_ankle_roll",
            "Right_Hip_Pitch": "right_hip_pitch",
            "Right_Hip_Roll": "right_hip_roll",
            "Right_Hip_Yaw": "right_hip_yaw",
            "Right_Knee_Pitch": "right_knee",
            "Right_Ankle_Pitch": "right_ankle_pitch",
            "Right_Ankle_Roll": "right_ankle_roll",
        },
        "tracked_bodies": (
            "Trunk", "Trunk",
            "Left_Arm_2", "Right_Arm_2",
            "Left_Arm_3", "Right_Arm_3",
            "left_hand_link", "right_hand_link",
            "Left_Hip_Roll", "Right_Hip_Roll",
            "Left_Shank", "Right_Shank",
            "left_foot_link", "right_foot_link",
        ),
        "default_q_overrides": {"left_shoulder_roll": -1.25, "right_shoulder_roll": 1.25, "left_elbow": -0.35, "right_elbow": 0.35},
    },
    # 14. Apptronik Apollo (31 DoF, neck_roll locked, primitive collision geoms added)
    {
        "robot_id": "apptronik_apollo",
        "oem": "Apptronik",
        "model_name": "Apollo (31-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/apptronik_apollo/apptronik_apollo.xml"),
        "nominal_height": 1.73,
        "lock_joints": ("neck_roll",),
        "drop_bodies": ("world_link",),
        "add_primitive_collisions": True,
        "foot_bodies": ("l_foot_link", "r_foot_link"),
        "joint_to_slot": {
            "torso_yaw": "waist_yaw",
            "torso_roll": "waist_roll",
            "torso_pitch": "waist_pitch",
            "neck_yaw": "head_yaw",
            "neck_pitch": "head_pitch",
            "l_shoulder_aa": "left_shoulder_roll",
            "l_shoulder_ie": "left_shoulder_yaw",
            "l_shoulder_fe": "left_shoulder_pitch",
            "l_elbow_fe": "left_elbow",
            "l_wrist_roll": "left_wrist_yaw",
            "l_wrist_yaw": "left_wrist_pitch",
            "l_wrist_pitch": "left_wrist_roll",
            "r_shoulder_aa": "right_shoulder_roll",
            "r_shoulder_ie": "right_shoulder_yaw",
            "r_shoulder_fe": "right_shoulder_pitch",
            "r_elbow_fe": "right_elbow",
            "r_wrist_roll": "right_wrist_yaw",
            "r_wrist_yaw": "right_wrist_pitch",
            "r_wrist_pitch": "right_wrist_roll",
            "l_hip_ie": "left_hip_yaw",
            "l_hip_aa": "left_hip_roll",
            "l_hip_fe": "left_hip_pitch",
            "l_knee_fe": "left_knee",
            "l_ankle_ie": "left_ankle_roll",
            "l_ankle_pd": "left_ankle_pitch",
            "r_hip_ie": "right_hip_yaw",
            "r_hip_aa": "right_hip_roll",
            "r_hip_fe": "right_hip_pitch",
            "r_knee_fe": "right_knee",
            "r_ankle_ie": "right_ankle_roll",
            "r_ankle_pd": "right_ankle_pitch",
        },
        "tracked_bodies": (
            "base_link", "torso_link",
            "l_shoulder_fe_link", "r_shoulder_fe_link",
            "l_elbow_fe_link", "r_elbow_fe_link",
            "l_wrist_pitch_link", "r_wrist_pitch_link",
            "l_hip_aa_link", "r_hip_aa_link",
            "l_knee_fe_link", "r_knee_fe_link",
            "l_foot_link", "r_foot_link",
        ),
    },
    # 15. ROBOTIS OP3 (20 DoF, 3.15 kg micro-humanoid)
    {
        "robot_id": "robotis_op3",
        "oem": "ROBOTIS",
        "model_name": "OP3 (20-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/robotis_op3/op3.xml"),
        "nominal_height": 0.51,
        "skip_axis_flip_slots": ("left_elbow", "right_elbow"),
        "joint_to_slot": {
            "head_pan": "head_yaw",
            "head_tilt": "head_pitch",
            "l_sho_pitch": "left_shoulder_pitch",
            "l_sho_roll": "left_shoulder_roll",
            "l_el": "left_elbow",
            "r_sho_pitch": "right_shoulder_pitch",
            "r_sho_roll": "right_shoulder_roll",
            "r_el": "right_elbow",
            "l_hip_yaw": "left_hip_yaw",
            "l_hip_roll": "left_hip_roll",
            "l_hip_pitch": "left_hip_pitch",
            "l_knee": "left_knee",
            "l_ank_pitch": "left_ankle_pitch",
            "l_ank_roll": "left_ankle_roll",
            "r_hip_yaw": "right_hip_yaw",
            "r_hip_roll": "right_hip_roll",
            "r_hip_pitch": "right_hip_pitch",
            "r_knee": "right_knee",
            "r_ank_pitch": "right_ankle_pitch",
            "r_ank_roll": "right_ankle_roll",
        },
        "tracked_bodies": (
            "body_link", "body_link",
            "l_sho_roll_link", "r_sho_roll_link",
            "l_el_link", "r_el_link",
            "l_el_link", "r_el_link",
            "l_hip_roll_link", "r_hip_roll_link",
            "l_knee_link", "r_knee_link",
            "l_ank_roll_link", "r_ank_roll_link",
        ),
        "default_q_overrides": {"left_shoulder_roll": -1.2, "right_shoulder_roll": 1.2, "left_elbow": -0.2, "right_elbow": 0.2},
    },
    # 16. Berkeley Humanoid Lite (22 DoF)
    {
        "robot_id": "berkeley_humanoid_lite",
        "oem": "UC Berkeley",
        "model_name": "Berkeley Humanoid Lite (22-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/berkeley_humanoid_lite/berkeley_humanoid_lite.xml"),
        "nominal_height": 0.88,
        "joint_to_slot": {
            "arm_left_shoulder_pitch_joint": "left_shoulder_pitch",
            "arm_left_shoulder_roll_joint": "left_shoulder_roll",
            "arm_left_shoulder_yaw_joint": "left_shoulder_yaw",
            "arm_left_elbow_pitch_joint": "left_elbow",
            "arm_left_elbow_roll_joint": "left_wrist_yaw",
            "arm_right_shoulder_pitch_joint": "right_shoulder_pitch",
            "arm_right_shoulder_roll_joint": "right_shoulder_roll",
            "arm_right_shoulder_yaw_joint": "right_shoulder_yaw",
            "arm_right_elbow_pitch_joint": "right_elbow",
            "arm_right_elbow_roll_joint": "right_wrist_yaw",
            "leg_left_hip_roll_joint": "left_hip_roll",
            "leg_left_hip_yaw_joint": "left_hip_yaw",
            "leg_left_hip_pitch_joint": "left_hip_pitch",
            "leg_left_knee_pitch_joint": "left_knee",
            "leg_left_ankle_pitch_joint": "left_ankle_pitch",
            "leg_left_ankle_roll_joint": "left_ankle_roll",
            "leg_right_hip_roll_joint": "right_hip_roll",
            "leg_right_hip_yaw_joint": "right_hip_yaw",
            "leg_right_hip_pitch_joint": "right_hip_pitch",
            "leg_right_knee_pitch_joint": "right_knee",
            "leg_right_ankle_pitch_joint": "right_ankle_pitch",
            "leg_right_ankle_roll_joint": "right_ankle_roll",
        },
        "tracked_bodies": (
            "base", "base",
            "arm_left_shoulder_roll", "arm_right_shoulder_roll",
            "arm_left_elbow_pitch", "arm_right_elbow_pitch",
            "arm_left_hand_link", "arm_right_hand_link",
            "leg_left_hip_roll", "leg_right_hip_roll",
            "leg_left_knee_pitch", "leg_right_knee_pitch",
            "leg_left_ankle_roll", "leg_right_ankle_roll",
        ),
    },
    # 17. Fourier GR-3 v2.1.1 (31 DoF)
    {
        "robot_id": "fourier_gr3",
        "oem": "Fourier Intelligence",
        "model_name": "GR-3 v2.1.1 (31-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/fourier_gr3v2_1_1/mjcf/gr3v2_1_1_dummy_hand.xml"),
        "nominal_height": 1.65,
        "joint_to_slot": {
            "waist_yaw_joint": "waist_yaw",
            "waist_roll_joint": "waist_roll",
            "waist_pitch_joint": "waist_pitch",
            "head_yaw_joint": "head_yaw",
            "head_pitch_joint": "head_pitch",
            "right_shoulder_pitch_joint": "right_shoulder_pitch",
            "right_shoulder_roll_joint": "right_shoulder_roll",
            "right_shoulder_yaw_joint": "right_shoulder_yaw",
            "right_elbow_pitch_joint": "right_elbow",
            "right_wrist_yaw_joint": "right_wrist_yaw",
            "right_wrist_pitch_joint": "right_wrist_pitch",
            "right_wrist_roll_joint": "right_wrist_roll",
            "left_shoulder_pitch_joint": "left_shoulder_pitch",
            "left_shoulder_roll_joint": "left_shoulder_roll",
            "left_shoulder_yaw_joint": "left_shoulder_yaw",
            "left_elbow_pitch_joint": "left_elbow",
            "left_wrist_yaw_joint": "left_wrist_yaw",
            "left_wrist_pitch_joint": "left_wrist_pitch",
            "left_wrist_roll_joint": "left_wrist_roll",
            "right_hip_pitch_joint": "right_hip_pitch",
            "right_hip_roll_joint": "right_hip_roll",
            "right_hip_yaw_joint": "right_hip_yaw",
            "right_knee_pitch_joint": "right_knee",
            "right_ankle_pitch_joint": "right_ankle_pitch",
            "right_ankle_roll_joint": "right_ankle_roll",
            "left_hip_pitch_joint": "left_hip_pitch",
            "left_hip_roll_joint": "left_hip_roll",
            "left_hip_yaw_joint": "left_hip_yaw",
            "left_knee_pitch_joint": "left_knee",
            "left_ankle_pitch_joint": "left_ankle_pitch",
            "left_ankle_roll_joint": "left_ankle_roll",
        },
        "tracked_bodies": (
            "base_link", "torso_link",
            "left_upper_arm_roll_link", "right_upper_arm_roll_link",
            "left_lower_arm_pitch_link", "right_lower_arm_pitch_link",
            "left_end_effector_link", "right_end_effector_link",
            "left_thigh_roll_link", "right_thigh_roll_link",
            "left_shank_pitch_link", "right_shank_pitch_link",
            "left_foot_roll_link", "right_foot_roll_link",
        ),
    },
    # 18. HighTorque Hi (25 DoF)
    {
        "robot_id": "hightorque_hi",
        "oem": "HighTorque",
        "model_name": "Hi (25-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/hightorque_hi/hi_25dof.xml"),
        "nominal_height": 0.95,
        "joint_to_slot": {
            "waist_joint": "waist_yaw",
            "l_hip_pitch_joint": "left_hip_pitch",
            "l_hip_roll_joint": "left_hip_roll",
            "l_thigh_joint": "left_hip_yaw",
            "l_calf_joint": "left_knee",
            "l_ankle_pitch_joint": "left_ankle_pitch",
            "l_ankle_roll_joint": "left_ankle_roll",
            "r_hip_pitch_joint": "right_hip_pitch",
            "r_hip_roll_joint": "right_hip_roll",
            "r_thigh_joint": "right_hip_yaw",
            "r_calf_joint": "right_knee",
            "r_ankle_pitch_joint": "right_ankle_pitch",
            "r_ankle_roll_joint": "right_ankle_roll",
            "l_shoulder_pitch_joint": "left_shoulder_pitch",
            "l_shoulder_roll_joint": "left_shoulder_roll",
            "l_upper_arm_joint": "left_shoulder_yaw",
            "l_elbow_joint": "left_elbow",
            "l_wrist_joint": "left_wrist_yaw",
            "r_shoulder_pitch_joint": "right_shoulder_pitch",
            "r_shoulder_roll_joint": "right_shoulder_roll",
            "r_upper_arm_joint": "right_shoulder_yaw",
            "r_elbow_joint": "right_elbow",
            "r_wrist_joint": "right_wrist_yaw",
            "head_yaw_joint": "head_yaw",
            "head_pitch_joint": "head_pitch",
        },
        "tracked_bodies": (
            "waist_link", "base_link",
            "l_shoulder_roll_link", "r_shoulder_roll_link",
            "l_elbow_link", "r_elbow_link",
            "l_wrist_link", "r_wrist_link",
            "l_hip_roll_link", "r_hip_roll_link",
            "l_calf_link", "r_calf_link",
            "l_ankle_roll_link", "r_ankle_roll_link",
        ),
    },
    # 19. Leju Kuavo S45 (28 DoF)
    {
        "robot_id": "kuavo_s45",
        "oem": "Leju Robotics",
        "model_name": "Kuavo S45 (28-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/kuavo_s45/biped_s45_collision.xml"),
        "nominal_height": 1.66,
        "joint_to_slot": {
            "leg_l1_joint": "left_hip_roll",
            "leg_l2_joint": "left_hip_yaw",
            "leg_l3_joint": "left_hip_pitch",
            "leg_l4_joint": "left_knee",
            "leg_l5_joint": "left_ankle_pitch",
            "leg_l6_joint": "left_ankle_roll",
            "leg_r1_joint": "right_hip_roll",
            "leg_r2_joint": "right_hip_yaw",
            "leg_r3_joint": "right_hip_pitch",
            "leg_r4_joint": "right_knee",
            "leg_r5_joint": "right_ankle_pitch",
            "leg_r6_joint": "right_ankle_roll",
            "zarm_l1_joint": "left_shoulder_pitch",
            "zarm_l2_joint": "left_shoulder_roll",
            "zarm_l3_joint": "left_shoulder_yaw",
            "zarm_l4_joint": "left_elbow",
            "zarm_l5_joint": "left_wrist_yaw",
            "zarm_l6_joint": "left_wrist_roll",
            "zarm_l7_joint": "left_wrist_pitch",
            "zarm_r1_joint": "right_shoulder_pitch",
            "zarm_r2_joint": "right_shoulder_roll",
            "zarm_r3_joint": "right_shoulder_yaw",
            "zarm_r4_joint": "right_elbow",
            "zarm_r5_joint": "right_wrist_yaw",
            "zarm_r6_joint": "right_wrist_roll",
            "zarm_r7_joint": "right_wrist_pitch",
            "zhead_1_joint": "head_yaw",
            "zhead_2_joint": "head_pitch",
        },
        "tracked_bodies": (
            "base_link", "base_link",
            "zarm_l2_link", "zarm_r2_link",
            "zarm_l4_link", "zarm_r4_link",
            "zarm_l7_link", "zarm_r7_link",
            "leg_l1_link", "leg_r1_link",
            "leg_l4_link", "leg_r4_link",
            "leg_l6_link", "leg_r6_link",
        ),
    },
    # 20. OpenLoong / AzureLoong (31 DoF)
    {
        "robot_id": "openloong",
        "oem": "OpenLoong",
        "model_name": "AzureLoong (31-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/openloong/AzureLoong.xml"),
        "nominal_height": 1.82,
        "skip_axis_flip_slots": (
            "left_shoulder_yaw", "right_shoulder_yaw",
            "left_elbow", "right_elbow",
            "left_wrist_roll", "right_wrist_roll",
            "left_wrist_pitch", "right_wrist_pitch",
        ),
        "joint_to_slot": {
            "J_head_yaw": "head_yaw",
            "J_head_pitch": "head_pitch",
            "J_arm_r_01": "right_shoulder_pitch",
            "J_arm_r_02": "right_shoulder_roll",
            "J_arm_r_03": "right_shoulder_yaw",
            "J_arm_r_04": "right_elbow",
            "J_arm_r_05": "right_wrist_roll",
            "J_arm_r_06": "right_wrist_pitch",
            "J_arm_r_07": "right_wrist_yaw",
            "J_arm_l_01": "left_shoulder_pitch",
            "J_arm_l_02": "left_shoulder_roll",
            "J_arm_l_03": "left_shoulder_yaw",
            "J_arm_l_04": "left_elbow",
            "J_arm_l_05": "left_wrist_roll",
            "J_arm_l_06": "left_wrist_pitch",
            "J_arm_l_07": "left_wrist_yaw",
            "J_waist_pitch": "waist_pitch",
            "J_waist_roll": "waist_roll",
            "J_waist_yaw": "waist_yaw",
            "J_hip_r_roll": "right_hip_roll",
            "J_hip_r_yaw": "right_hip_yaw",
            "J_hip_r_pitch": "right_hip_pitch",
            "J_knee_r_pitch": "right_knee",
            "J_ankle_r_pitch": "right_ankle_pitch",
            "J_ankle_r_roll": "right_ankle_roll",
            "J_hip_l_roll": "left_hip_roll",
            "J_hip_l_yaw": "left_hip_yaw",
            "J_hip_l_pitch": "left_hip_pitch",
            "J_knee_l_pitch": "left_knee",
            "J_ankle_l_pitch": "left_ankle_pitch",
            "J_ankle_l_roll": "left_ankle_roll",
        },
        "tracked_bodies": (
            "Link_waist_yaw", "base_link",
            "Link_arm_l_02", "Link_arm_r_02",
            "Link_arm_l_04", "Link_arm_r_04",
            "Link_arm_l_07", "Link_arm_r_07",
            "Link_hip_l_roll", "Link_hip_r_roll",
            "Link_knee_l_pitch", "Link_knee_r_pitch",
            "Link_ankle_l_roll", "Link_ankle_r_roll",
        ),
        "default_q_overrides": {"left_shoulder_roll": -1.30, "right_shoulder_roll": 1.30, "left_elbow": 0.40, "right_elbow": 0.40},
    },
    # 21. X-Humanoid TienKung (20 DoF)
    {
        "robot_id": "tienkung",
        "oem": "X-Humanoid",
        "model_name": "TienKung (20-DoF)",
        "split": "train",
        "src_xml": str(SOURCES_ROOT / "GMR/assets/tienkung/mjcf/tienkung.xml"),
        "nominal_height": 1.63,
        "joint_to_slot": {
            "hip_roll_l_joint": "left_hip_roll",
            "hip_pitch_l_joint": "left_hip_pitch",
            "hip_yaw_l_joint": "left_hip_yaw",
            "knee_pitch_l_joint": "left_knee",
            "ankle_pitch_l_joint": "left_ankle_pitch",
            "ankle_roll_l_joint": "left_ankle_roll",
            "hip_roll_r_joint": "right_hip_roll",
            "hip_pitch_r_joint": "right_hip_pitch",
            "hip_yaw_r_joint": "right_hip_yaw",
            "knee_pitch_r_joint": "right_knee",
            "ankle_pitch_r_joint": "right_ankle_pitch",
            "ankle_roll_r_joint": "right_ankle_roll",
            "shoulder_pitch_l_joint": "left_shoulder_pitch",
            "shoulder_roll_l_joint": "left_shoulder_roll",
            "shoulder_yaw_l_joint": "left_shoulder_yaw",
            "elbow_pitch_l_joint": "left_elbow",
            "shoulder_pitch_r_joint": "right_shoulder_pitch",
            "shoulder_roll_r_joint": "right_shoulder_roll",
            "shoulder_yaw_r_joint": "right_shoulder_yaw",
            "elbow_pitch_r_joint": "right_elbow",
        },
        "tracked_bodies": (
            "Base_link", "Base_link",
            "shoulder_roll_l_link", "shoulder_roll_r_link",
            "elbow_pitch_l_link", "elbow_pitch_r_link",
            "left_hand", "right_hand",
            "hip_roll_l_link", "hip_roll_r_link",
            "knee_pitch_l_link", "knee_pitch_r_link",
            "ankle_roll_l_link", "ankle_roll_r_link",
        ),
    },
    # 22. HELD-OUT UNSEEN EVAL #1: Fourier N1 (23 DoF)
    {
        "robot_id": "fourier_n1",
        "oem": "Fourier Intelligence",
        "model_name": "N1 (23-DoF) [HELD-OUT EVAL]",
        "split": "heldout_eval",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/fourier_n1/n1.xml"),
        "nominal_height": 1.30,
        "joint_to_slot": {
            "left_hip_pitch_joint": "left_hip_pitch",
            "left_hip_roll_joint": "left_hip_roll",
            "left_hip_yaw_joint": "left_hip_yaw",
            "left_knee_pitch_joint": "left_knee",
            "left_ankle_roll_joint": "left_ankle_roll",
            "left_ankle_pitch_joint": "left_ankle_pitch",
            "right_hip_pitch_joint": "right_hip_pitch",
            "right_hip_roll_joint": "right_hip_roll",
            "right_hip_yaw_joint": "right_hip_yaw",
            "right_knee_pitch_joint": "right_knee",
            "right_ankle_roll_joint": "right_ankle_roll",
            "right_ankle_pitch_joint": "right_ankle_pitch",
            "waist_yaw_joint": "waist_yaw",
            "left_shoulder_pitch_joint": "left_shoulder_pitch",
            "left_shoulder_roll_joint": "left_shoulder_roll",
            "left_shoulder_yaw_joint": "left_shoulder_yaw",
            "left_elbow_pitch_joint": "left_elbow",
            "left_wrist_yaw_joint": "left_wrist_roll",
            "right_shoulder_pitch_joint": "right_shoulder_pitch",
            "right_shoulder_roll_joint": "right_shoulder_roll",
            "right_shoulder_yaw_joint": "right_shoulder_yaw",
            "right_elbow_pitch_joint": "right_elbow",
            "right_wrist_yaw_joint": "right_wrist_roll",
        },
        "tracked_bodies": (
            "base_link", "torso_link",
            "left_upper_arm_roll_link", "right_upper_arm_roll_link",
            "left_lower_arm_pitch_link", "right_lower_arm_pitch_link",
            "left_end_effector_link", "right_end_effector_link",
            "left_thigh_roll_link", "right_thigh_roll_link",
            "left_shank_pitch_link", "right_shank_pitch_link",
            "left_foot_pitch_link", "right_foot_pitch_link",
        ),
        "default_q_overrides": {"left_elbow": 0.35, "right_elbow": 0.35},
    },
    # 23. HELD-OUT UNSEEN EVAL #2: PAL TALOS (30 DoF, grippers locked)
    {
        "robot_id": "pal_talos",
        "oem": "PAL Robotics",
        "model_name": "TALOS (30-DoF) [HELD-OUT EVAL]",
        "split": "heldout_eval",
        "src_xml": str(SOURCES_ROOT / "mujoco_menagerie/pal_talos/talos.xml"),
        "nominal_height": 1.75,
        "skip_axis_flip_slots": ("left_shoulder_pitch", "right_shoulder_pitch"),
        "lock_joints": (
            "gripper_left_joint",
            "gripper_left_inner_double_joint",
            "gripper_left_fingertip_1_joint",
            "gripper_left_fingertip_2_joint",
            "gripper_left_motor_single_joint",
            "gripper_left_inner_single_joint",
            "gripper_left_fingertip_3_joint",
            "gripper_right_joint",
            "gripper_right_inner_double_joint",
            "gripper_right_fingertip_1_joint",
            "gripper_right_fingertip_2_joint",
            "gripper_right_motor_single_joint",
            "gripper_right_inner_single_joint",
            "gripper_right_fingertip_3_joint",
        ),
        "joint_to_slot": {
            "torso_1_joint": "waist_yaw",
            "torso_2_joint": "waist_pitch",
            "head_1_joint": "head_pitch",
            "head_2_joint": "head_yaw",
            "arm_left_1_joint": "left_shoulder_pitch",
            "arm_left_2_joint": "left_shoulder_roll",
            "arm_left_3_joint": "left_shoulder_yaw",
            "arm_left_4_joint": "left_elbow",
            "arm_left_5_joint": "left_wrist_yaw",
            "arm_left_6_joint": "left_wrist_roll",
            "arm_left_7_joint": "left_wrist_pitch",
            "arm_right_1_joint": "right_shoulder_pitch",
            "arm_right_2_joint": "right_shoulder_roll",
            "arm_right_3_joint": "right_shoulder_yaw",
            "arm_right_4_joint": "right_elbow",
            "arm_right_5_joint": "right_wrist_yaw",
            "arm_right_6_joint": "right_wrist_roll",
            "arm_right_7_joint": "right_wrist_pitch",
            "leg_left_1_joint": "left_hip_yaw",
            "leg_left_2_joint": "left_hip_roll",
            "leg_left_3_joint": "left_hip_pitch",
            "leg_left_4_joint": "left_knee",
            "leg_left_5_joint": "left_ankle_pitch",
            "leg_left_6_joint": "left_ankle_roll",
            "leg_right_1_joint": "right_hip_yaw",
            "leg_right_2_joint": "right_hip_roll",
            "leg_right_3_joint": "right_hip_pitch",
            "leg_right_4_joint": "right_knee",
            "leg_right_5_joint": "right_ankle_pitch",
            "leg_right_6_joint": "right_ankle_roll",
        },
        "tracked_bodies": (
            "base_link", "torso_2_link",
            "arm_left_2_link", "arm_right_2_link",
            "arm_left_4_link", "arm_right_4_link",
            "arm_left_7_link", "arm_right_7_link",
            "leg_left_2_link", "leg_right_2_link",
            "leg_left_4_link", "leg_right_4_link",
            "leg_left_6_link", "leg_right_6_link",
        ),
    },
]


def _resolve_mesh_paths(spec: mujoco.MjSpec, src_xml: str) -> None:
    """Resolve all mesh & texture file paths to absolute paths so compiled XML loads from anywhere."""
    xml_dir = Path(src_xml).resolve().parent
    base_meshdir = (xml_dir / spec.meshdir).resolve() if spec.meshdir else xml_dir
    spec.meshdir = ""
    spec.strippath = False
    for mesh in spec.meshes:
        if mesh.file:
            cand = (base_meshdir / mesh.file).resolve()
            if not cand.exists():
                cand = (xml_dir / mesh.file).resolve()
            mesh.file = str(cand)
    base_texdir = (xml_dir / spec.texturedir).resolve() if spec.texturedir else xml_dir
    for tex in spec.textures:
        if tex.file:
            cand = (base_texdir / tex.file).resolve()
            if not cand.exists():
                cand = (xml_dir / tex.file).resolve()
            if cand.exists():
                tex.file = str(cand)
    spec.texturedir = ""


def _add_primitive_collisions(spec: mujoco.MjSpec, foot_bodies: tuple[str, ...]) -> None:
    """Add clean primitive collision geoms when raw MJCF has visual-only meshes (e.g. Apollo)."""
    body_map = {b.name: b for b in spec.bodies}
    for fb_name in foot_bodies:
        b = body_map.get(fb_name)
        if b is None:
            continue
        g = b.add_geom()
        g.name = f"{fb_name}_col_box"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [0.03, 0.0, -0.045]
        g.size = [0.12, 0.055, 0.025]
        g.contype = 1
        g.conaffinity = 1
        g.rgba = [0.3, 0.6, 0.9, 0.35]
        g.group = 3
    for bname, size in (("base_link", [0.12, 0.14, 0.09]), ("torso_link", [0.14, 0.17, 0.22])):
        b = body_map.get(bname)
        if b is None:
            continue
        g = b.add_geom()
        g.name = f"{bname}_col_box"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [0.0, 0.0, 0.0]
        g.size = size
        g.contype = 1
        g.conaffinity = 1
        g.rgba = [0.3, 0.6, 0.9, 0.25]
        g.group = 3


def test_pd_stand(mjcf_path: str, nominal_specs: dict[str, list[float]], height: float) -> dict[str, Any]:
    """Attach a temporary flat floor plane via MjSpec and run 50 steps of standing PD control on CPU."""
    spec = mujoco.MjSpec.from_file(mjcf_path)
    floor = spec.worldbody.add_geom()
    floor.name = "_verify_floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [20.0, 20.0, 0.1]
    floor.contype = 1
    floor.conaffinity = 1
    floor.friction = [1.0, 0.005, 0.0001]

    # Ensure actuators exist in temporary test spec (e.g. mjlab g1.xml has actuators added externally)
    if len(spec.actuators) == 0:
        for j in spec.joints:
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            if j.name in nominal_specs:
                tau = float(nominal_specs[j.name][3])
                act = spec.add_actuator()
                act.name = f"_test_act_{j.name}"
                act.trntype = mujoco.mjtTrn.mjTRN_JOINT
                act.target = j.name
                act.ctrllimited = True
                act.ctrlrange = [-tau, tau]
                act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    m = spec.compile()
    m.opt.timestep = 0.005
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    d = mujoco.MjData(m)

    j2id = {m.joint(i).name: i for i in range(m.njnt)}
    free_qadr = None
    for i in range(m.njnt):
        if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE:
            free_qadr = int(m.jnt_qposadr[i])
            break
    for jname, sp in nominal_specs.items():
        if jname in j2id:
            jid = j2id[jname]
            d.qpos[int(m.jnt_qposadr[jid])] = float(sp[5])
            dadr = int(m.jnt_dofadr[jid])
            if m.dof_armature[dadr] < float(sp[2]):
                m.dof_armature[dadr] = float(sp[2])
            if m.dof_damping[dadr] < 0.05 * float(sp[1]):
                m.dof_damping[dadr] = max(0.05 * float(sp[1]), 0.05)
    mujoco.mj_forward(m, d)

    # Calibrate standing root z so lowest collision geom rests cleanly on z=0
    col_z_mins = []
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if m.geom_contype[gi] == 0 and m.geom_conaffinity[gi] == 0:
            continue
        gz = float(d.geom_xpos[gi, 2])
        rbound = float(m.geom_rbound[gi])
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_BOX:
            R = d.geom_xmat[gi].reshape(3, 3)
            half_z = float(np.abs(R[2, :]) @ m.geom_size[gi])
        elif m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_SPHERE:
            half_z = float(m.geom_size[gi, 0])
        elif m.geom_type[gi] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            R = d.geom_xmat[gi].reshape(3, 3)
            half_z = abs(float(R[2, 2])) * float(m.geom_size[gi, 1]) + float(m.geom_size[gi, 0])
        else:
            half_z = min(rbound * 0.5, 0.06 * height)
        col_z_mins.append(gz - half_z)
    min_z = min(col_z_mins) if col_z_mins else float(d.xpos[1:, 2].min()) - 0.04 * height
    if free_qadr is not None:
        d.qpos[free_qadr + 2] += 0.005 - min_z
        d.qpos[free_qadr + 3 : free_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    stand_root_z = float(d.qpos[free_qadr + 2]) if free_qadr is not None else 0.0

    # Map actuators to joint specs
    act_info = []
    for ai in range(m.nu):
        jid = int(m.actuator_trnid[ai, 0])
        jname = m.joint(jid).name
        if jname in nominal_specs:
            kp, kd, arm, tau, vel, q0, ascale = nominal_specs[jname]
            act_info.append((ai, int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid]), kp, kd, tau, q0))

    # 50 control steps (4 substeps @ 0.005s = 1.0s)
    ok = True
    max_qvel = 0.0
    for _ in range(50):
        for _ in range(4):
            for ai, qadr, dadr, kp, kd, tau, q0 in act_info:
                u = kp * (q0 - float(d.qpos[qadr])) - kd * float(d.qvel[dadr])
                d.ctrl[ai] = float(np.clip(u, -tau, tau))
            mujoco.mj_step(m, d)
            if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
                ok = False
                break
            max_qvel = max(max_qvel, float(np.abs(d.qvel).max()))
        if not ok:
            break

    end_root_z = float(d.qpos[free_qadr + 2]) if free_qadr is not None else 0.0
    fell_through_floor = bool(d.xpos[1:, 2].min() < -0.15)
    return {
        "pd_ok": bool(ok and max_qvel < 200.0 and not fell_through_floor),
        "stand_root_z": round(stand_root_z, 4),
        "end_root_z": round(end_root_z, 4),
        "max_qvel": round(max_qvel, 3),
    }


def harvest_one(cfg: dict[str, Any]) -> dict[str, Any]:
    robot_id = cfg["robot_id"]
    src_xml = cfg["src_xml"]
    assert os.path.exists(src_xml), f"Missing source XML for {robot_id}: {src_xml}"

    if cfg.get("preserve_original", False):
        base_cfg = BASE_ROBOT_REGISTRY[robot_id]
        m = mujoco.MjModel.from_xml_path(src_xml)
        mass = float(m.body_mass.sum())
        specs_json = {k: [float(x) for x in v] for k, v in base_cfg["nominal_specs"].items()}
        axis_signs = {k: 1 for k in cfg["joint_to_slot"]}
        pd_res = test_pd_stand(src_xml, specs_json, float(cfg["nominal_height"]))
        return {
            "robot_id": robot_id,
            "kind": "commercial",
            "split": cfg["split"],
            "oem": cfg["oem"],
            "model_name": cfg["model_name"],
            "base_robot_id": robot_id,
            "mjcf_path": src_xml,
            "source_xml": src_xml,
            "num_dof": len(cfg["joint_to_slot"]),
            "mass": round(mass, 4),
            "nominal_height": float(cfg["nominal_height"]),
            "stand_root_z": pd_res["stand_root_z"],
            "joint_to_slot": dict(cfg["joint_to_slot"]),
            "axis_signs": axis_signs,
            "tracked_bodies": list(cfg["tracked_bodies"]),
            "nominal_specs": specs_json,
            "pd_stand_check": pd_res,
        }

    # 1. Load raw MjModel first to inspect true neutral world axes
    m_raw = mujoco.MjModel.from_xml_path(src_xml)
    d_raw = mujoco.MjData(m_raw)
    mujoco.mj_forward(m_raw, d_raw)
    raw_world_axes = {
        m_raw.joint(i).name: d_raw.xaxis[i].copy()
        for i in range(m_raw.njnt)
        if m_raw.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    }

    # 2. Load MjSpec for clean XML canonicalization
    spec = mujoco.MjSpec.from_file(src_xml)
    _resolve_mesh_paths(spec, src_xml)

    for eq in list(spec.equalities):
        spec.delete(eq)
    for s in list(spec.sensors):
        spec.delete(s)
    for kf in list(spec.keys):
        spec.delete(kf)
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)

    # Remove unwanted dummy bodies
    drop_bodies = set(cfg.get("drop_bodies", ()))
    if drop_bodies:
        body_by_name = {b.name: b for b in spec.bodies}
        drop_joint_names: set[str] = set()
        for bname in drop_bodies:
            b = body_by_name.get(bname)
            if b is not None:
                for j in b.joints:
                    drop_joint_names.add(j.name)
        for act in list(spec.actuators):
            if act.target in drop_joint_names:
                spec.delete(act)
        for bname in drop_bodies:
            b = body_by_name.get(bname)
            if b is not None:
                spec.delete(b)

    # Lock (delete) extra joints not in 31-slot mapping
    lock_joints = set(cfg.get("lock_joints", ()))
    j2slot = cfg["joint_to_slot"]
    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            if not j.name:
                j.name = "floating_base_joint"
            continue
        if j.name in lock_joints or j.name not in j2slot:
            for act in list(spec.actuators):
                if act.target == j.name:
                    spec.delete(act)
            spec.delete(j)

    # Delete all existing actuators so we rebuild clean matched motor actuators
    for act in list(spec.actuators):
        spec.delete(act)

    if cfg.get("add_primitive_collisions", False):
        _add_primitive_collisions(spec, cfg["foot_bodies"])

    # Canonicalize joint axes & enforce finite joint limits
    skip_flip = set(cfg.get("skip_axis_flip_slots", ()))
    axis_signs: dict[str, int] = {}
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        sname = j2slot[j.name]
        lo, hi = float(j.range[0]), float(j.range[1])
        if abs(hi - lo) < 1e-4:
            lo, hi = DEFAULT_SLOT_LIMITS[sname]
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            j.range = [lo, hi]
        else:
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE

        wax = raw_world_axes.get(j.name, np.array(j.axis, dtype=np.float64))
        cax = np.array(SLOT_CANONICAL_AXIS[sname], dtype=np.float64)
        dot = float(np.dot(wax, cax))
        if sname not in skip_flip and dot < -0.25:
            j.axis = [-float(j.axis[0]), -float(j.axis[1]), -float(j.axis[2])]
            j.range = [-hi, -lo]
            axis_signs[j.name] = -1
        else:
            axis_signs[j.name] = 1

    # Ensure valid positive mass/inertia on all non-world bodies
    for b in spec.bodies:
        if b.name == "world":
            continue
        if float(b.mass) <= 1e-5:
            b.mass = 1e-3
            b.inertia = [1e-5, 1e-5, 1e-5]

    m_tmp = spec.compile()
    total_mass = float(m_tmp.body_mass.sum())
    height = float(cfg["nominal_height"])
    dq_overrides = cfg.get("default_q_overrides", {})

    nominal_specs: dict[str, list[float]] = {}
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        sname = j2slot[j.name]
        lo, hi = float(j.range[0]), float(j.range[1])
        sp = compute_nominal_specs_for_slot(
            sname, total_mass, height, lo, hi, default_q_override=dq_overrides.get(sname)
        )
        kp, kd, arm, tau, vel, q0, ascale = sp
        stable_arm = max(arm, 0.015 * kd, 0.0006 * kp)
        nominal_specs[j.name] = [kp, kd, stable_arm, tau, vel, q0, ascale]
        if float(j.armature) < stable_arm:
            j.armature = stable_arm
        damp0 = float(j.damping[0]) if np.ndim(j.damping) > 0 else float(j.damping)
        if damp0 < 1e-5:
            if np.ndim(j.damping) > 0:
                j.damping[0] = max(0.05 * kd, 0.05)
            else:
                j.damping = max(0.05 * kd, 0.05)

        act = spec.add_actuator()
        act.name = f"act_{j.name}"
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.target = j.name
        act.ctrllimited = True
        act.ctrlrange = [-tau, tau]
        act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    out_dir = COMMERCIAL_DIR / robot_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xml = out_dir / f"{robot_id}.xml"
    out_xml.write_text(spec.to_xml(), encoding="utf-8")

    # Verify MjModel.from_xml_path + standing PD
    m_final = mujoco.MjModel.from_xml_path(str(out_xml))
    assert int(m_final.body_jntnum.max()) <= 1, f"{robot_id}: multi-joint body detected!"
    all_body_names = {m_final.body(b).name for b in range(1, m_final.nbody)}
    for tb in cfg["tracked_bodies"]:
        assert tb in all_body_names, f"{robot_id}: missing tracked body {tb}"
    n_free = sum(1 for i in range(m_final.njnt) if m_final.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
    assert n_free == 1, f"{robot_id}: expected 1 freejoint, got {n_free}"

    pd_res = test_pd_stand(str(out_xml), nominal_specs, height)

    return {
        "robot_id": robot_id,
        "kind": "commercial",
        "split": cfg["split"],
        "oem": cfg["oem"],
        "model_name": cfg["model_name"],
        "base_robot_id": robot_id,
        "mjcf_path": str(out_xml),
        "source_xml": src_xml,
        "num_dof": len(nominal_specs),
        "mass": round(float(m_final.body_mass.sum()), 4),
        "nominal_height": height,
        "stand_root_z": pd_res["stand_root_z"],
        "joint_to_slot": dict(j2slot),
        "axis_signs": axis_signs,
        "tracked_bodies": list(cfg["tracked_bodies"]),
        "nominal_specs": nominal_specs,
        "pd_stand_check": pd_res,
    }


def harvest_all() -> dict[str, Any]:
    COMMERCIAL_DIR.mkdir(parents=True, exist_ok=True)
    entries: dict[str, Any] = {}
    failed: list[tuple[str, str]] = []
    for cfg in COMMERCIAL_SPECS:
        rid = cfg["robot_id"]
        try:
            entry = harvest_one(cfg)
            entries[rid] = entry
            pd = entry["pd_stand_check"]
            flips = sum(1 for v in entry["axis_signs"].values() if v == -1)
            print(
                f"[OK] {rid:24s} | {entry['split']:12s} | {entry['num_dof']:2d} DoF | "
                f"{entry['mass']:6.2f} kg | {entry['nominal_height']:.2f} m | "
                f"flips={flips:2d} | pd_ok={pd['pd_ok']} (z:{pd['stand_root_z']:.2f}->{pd['end_root_z']:.2f}, max_qd={pd['max_qvel']:.1f})"
            )
        except Exception as e:
            failed.append((rid, str(e)))
            print(f"[FAIL] {rid}: {e}")
            traceback.print_exc()

    manifest = {
        "num_commercial": len(entries),
        "num_train": sum(1 for e in entries.values() if e["split"] == "train"),
        "num_heldout_eval": sum(1 for e in entries.values() if e["split"] == "heldout_eval"),
        "robots": entries,
        "failed": failed,
    }
    COMMERCIAL_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nSaved {COMMERCIAL_MANIFEST}: {manifest['num_commercial']} commercial robots "
        f"({manifest['num_train']} train, {manifest['num_heldout_eval']} held-out eval, {len(failed)} failed)"
    )
    return manifest


if __name__ == "__main__":
    harvest_all()
