"""Unified registry for the 60+ URA Cross-Embodiment Humanoid Robot Zoo.

Exposes clean APIs for ura-core and evaluation pipelines:
- list_all_robots() / list_train_robots() / list_eval_robots()
- list_commercial_robots() / list_procedural_robots()
- get_robot_entry(robot_id) -> ZooRobotEntry
- build_zoo_morphology(robot_id, device, spec_scales, log_normal_noise_std, rng) -> RobotMorphology
- sample_randomized_zoo_morphology(robot_id, device, log_normal_noise_std, rng) -> (RobotMorphology, scales)
- build_zoo_fk(robot_id, device) -> DifferentiableFK
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import mujoco
import numpy as np
import torch

from ura.fk import DifferentiableFK
from ura.interfaces import (
    MORPH_DIM,
    MORPH_SLOT_FEAT_DIM,
    NUM_SLOTS,
    SLOT_CHAIN_DEPTH,
    SLOT_CHAIN_IDX,
    SLOT_NAME_TO_IDX,
    SLOT_NAMES,
    TRACKED_BODY_CANONICAL_NAMES,
)
from ura.morphology import (
    G1_REF_HEIGHT,
    G1_REF_MASS,
    GRAVITY,
    RobotMorphology,
    _compute_subtree_masses,
    build_morphology as build_base_morphology,
)

ZOO_DATA_ROOT = Path("/root/autodl-tmp/URA-repro-data/robot_zoo")
COMMERCIAL_MANIFEST = ZOO_DATA_ROOT / "commercial" / "commercial_manifest.json"
PROCEDURAL_MANIFEST = ZOO_DATA_ROOT / "procedural" / "procedural_manifest.json"


@dataclass(frozen=True)
class ZooRobotEntry:
    robot_id: str
    kind: str  # "commercial" | "procedural"
    split: str  # "train" | "heldout_eval"
    oem: str
    model_name: str
    base_robot_id: str
    mjcf_path: str
    num_dof: int
    mass: float
    nominal_height: float
    stand_root_z: float
    joint_to_slot: dict[str, str]
    axis_signs: dict[str, int]
    tracked_bodies: tuple[str, ...]
    nominal_specs: dict[str, tuple[float, float, float, float, float, float, float]]


_CACHE: dict[str, ZooRobotEntry] | None = None


def _load_registry(force_reload: bool = False) -> dict[str, ZooRobotEntry]:
    global _CACHE
    if _CACHE is not None and not force_reload:
        return _CACHE
    entries: dict[str, ZooRobotEntry] = {}
    for mf_path in (COMMERCIAL_MANIFEST, PROCEDURAL_MANIFEST):
        if not mf_path.exists():
            continue
        data = json.loads(mf_path.read_text(encoding="utf-8"))
        for rid, rec in data.get("robots", {}).items():
            specs = {
                jn: tuple(float(x) for x in vals)
                for jn, vals in rec["nominal_specs"].items()
            }
            entries[rid] = ZooRobotEntry(
                robot_id=rid,
                kind=rec["kind"],
                split=rec["split"],
                oem=rec["oem"],
                model_name=rec["model_name"],
                base_robot_id=rec["base_robot_id"],
                mjcf_path=rec["mjcf_path"],
                num_dof=int(rec["num_dof"]),
                mass=float(rec["mass"]),
                nominal_height=float(rec["nominal_height"]),
                stand_root_z=float(rec["stand_root_z"]),
                joint_to_slot=dict(rec["joint_to_slot"]),
                axis_signs={k: int(v) for k, v in rec.get("axis_signs", {}).items()},
                tracked_bodies=tuple(rec["tracked_bodies"]),
                nominal_specs=specs,  # type: ignore[arg-type]
            )
    _CACHE = entries
    return entries


def list_all_robots() -> tuple[str, ...]:
    return tuple(_load_registry().keys())


def list_train_robots() -> tuple[str, ...]:
    return tuple(rid for rid, e in _load_registry().items() if e.split == "train")


def list_eval_robots() -> tuple[str, ...]:
    return tuple(rid for rid, e in _load_registry().items() if e.split == "heldout_eval")


def list_commercial_robots(split: str | None = None) -> tuple[str, ...]:
    return tuple(
        rid
        for rid, e in _load_registry().items()
        if e.kind == "commercial" and (split is None or e.split == split)
    )


def list_procedural_robots() -> tuple[str, ...]:
    return tuple(rid for rid, e in _load_registry().items() if e.kind == "procedural")


def get_robot_entry(robot_id: str) -> ZooRobotEntry:
    reg = _load_registry()
    if robot_id not in reg:
        raise KeyError(f"Unknown zoo robot {robot_id!r}; available: {len(reg)} robots.")
    return reg[robot_id]


def build_zoo_morphology(
    robot_id: str,
    device: torch.device | str = "cpu",
    spec_scales: Mapping[str, float | np.ndarray] | None = None,
    log_normal_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> RobotMorphology:
    """Build canonical 31-slot RobotMorphology & exact 722-D kappa_r for ANY zoo robot.

    For adam_v2 and unitree_g1, delegates directly to ura.morphology.build_morphology so output is
    100% bit-identical to existing ura-core checkpoints.
    """
    if robot_id in ("adam_v2", "unitree_g1"):
        return build_base_morphology(
            robot_name=robot_id,
            device=device,
            spec_scales=spec_scales,
            log_normal_noise_std=log_normal_noise_std,
            rng=rng,
        )

    entry = get_robot_entry(robot_id)
    mjcf_path = entry.mjcf_path
    if not os.path.exists(mjcf_path):
        raise FileNotFoundError(f"MJCF not found for {robot_id}: {mjcf_path}")

    m = mujoco.MjModel.from_xml_path(mjcf_path)
    d = mujoco.MjData(m)
    joint_to_slot_name = entry.joint_to_slot
    specs = entry.nominal_specs

    native_joint_names = tuple(
        m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    )
    J = len(native_joint_names)
    native_to_slot = tuple(SLOT_NAME_TO_IDX[joint_to_slot_name[n]] for n in native_joint_names)
    slot_to_native_list = [-1] * NUM_SLOTS
    for k, s in enumerate(native_to_slot):
        slot_to_native_list[s] = k
    slot_to_native = tuple(slot_to_native_list)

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

    height = float(entry.nominal_height)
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

    # Safe tracked-body fallback positions for 9 global body features (works for 18-31 DoF!)
    bpos: dict[str, np.ndarray] = {}
    for canonical_name, mj_bname in zip(TRACKED_BODY_CANONICAL_NAMES, entry.tracked_bodies):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, mj_bname)
        bpos[canonical_name] = d.xpos[bid].copy()

    def _pt(slot_cands: tuple[str, ...], body_fallback: str) -> np.ndarray:
        for sc in slot_cands:
            if sc in slot_anchors:
                return slot_anchors[sc]
        return bpos[body_fallback]

    def _dist_p(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    l_hip = _pt(("left_hip_pitch", "left_hip_roll"), "left_hip")
    r_hip = _pt(("right_hip_pitch", "right_hip_roll"), "right_hip")
    l_knee = _pt(("left_knee",), "left_knee")
    r_knee = _pt(("right_knee",), "right_knee")
    l_ank = _pt(("left_ankle_pitch", "left_ankle_roll"), "left_ankle")
    r_ank = _pt(("right_ankle_pitch", "right_ankle_roll"), "right_ankle")
    l_sh = _pt(("left_shoulder_pitch", "left_shoulder_roll"), "left_shoulder")
    r_sh = _pt(("right_shoulder_pitch", "right_shoulder_roll"), "right_shoulder")
    l_el = _pt(("left_elbow",), "left_elbow")
    r_el = _pt(("right_elbow",), "right_elbow")
    l_wr = _pt(("left_wrist_yaw", "left_wrist_roll", "left_wrist_pitch"), "left_wrist")
    r_wr = _pt(("right_wrist_yaw", "right_wrist_roll", "right_wrist_pitch"), "right_wrist")

    thigh = 0.5 * (_dist_p(l_hip, l_knee) + _dist_p(r_hip, r_knee))
    shank = 0.5 * (_dist_p(l_knee, l_ank) + _dist_p(r_knee, r_ank))
    upper_arm = 0.5 * (_dist_p(l_sh, l_el) + _dist_p(r_sh, r_el))
    forearm = 0.5 * (_dist_p(l_el, l_wr) + _dist_p(r_el, r_wr))
    if forearm < 1e-3:
        # Robots without distinct wrist body (e.g. unitree_h1, robotis_op3): estimate forearm ~ 0.85 * upper_arm
        forearm = 0.85 * max(upper_arm, 0.10 * height)
    shoulder_mid = 0.5 * (l_sh + r_sh)
    hip_mid = 0.5 * (l_hip + r_hip)
    torso_len = float(np.linalg.norm(shoulder_mid - hip_mid))
    hip_width = _dist_p(l_hip, r_hip)
    shoulder_width = _dist_p(l_sh, r_sh)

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

    if log_normal_noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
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
        name=robot_id,
        mjcf_path=mjcf_path,
        native_joint_names=native_joint_names,
        tracked_body_names=entry.tracked_bodies,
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


def sample_randomized_zoo_morphology(
    robot_id: str,
    device: torch.device | str = "cpu",
    log_normal_noise_std: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[RobotMorphology, dict[str, np.ndarray | float]]:
    """Sample a randomized nominal-spec morphology per URA Section 3.4 augmentation."""
    gen = rng if rng is not None else np.random.default_rng()
    scales: dict[str, np.ndarray | float] = {
        "kp": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "kd": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "torque": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "vel": gen.uniform(0.7, 1.3, size=(NUM_SLOTS,)).astype(np.float32),
        "armature": gen.uniform(0.5, 2.0, size=(NUM_SLOTS,)).astype(np.float32),
        "mass": float(gen.uniform(0.8, 1.2)),
    }
    morph = build_zoo_morphology(
        robot_id=robot_id,
        device=device,
        spec_scales=scales,
        log_normal_noise_std=log_normal_noise_std,
        rng=gen,
    )
    return morph, scales


def build_zoo_fk(robot_id: str, device: torch.device | str = "cpu") -> DifferentiableFK:
    """Build exact DifferentiableFK module for any robot in the zoo."""
    morph = build_zoo_morphology(robot_id, device=device)
    return DifferentiableFK(morph, device=device)


def build_mjlab_entity_cfg(robot_id: str, soft_joint_pos_limit_factor: float = 0.9):
    """Build a ready-to-compile mjlab EntityCfg (for MuJoCo-Warp) for ANY of the 68 zoo robots.

    Clears raw motor actuators and attaches matched BuiltinPositionActuatorCfg per joint using
    the robot's exact nominal (kp, kd, armature, torque_limit, default_q) specs.
    """
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    entry = get_robot_entry(robot_id)
    mjcf_path = entry.mjcf_path

    def _spec_fn() -> mujoco.MjSpec:
        sp = mujoco.MjSpec.from_file(mjcf_path)
        for act in list(sp.actuators):
            sp.delete(act)
        return sp

    actuators = []
    init_jpos: dict[str, float] = {}
    for jn, sp in entry.nominal_specs.items():
        kp, kd, arm, tau, vel, q0, ascale = sp
        init_jpos[jn] = float(q0)
        actuators.append(
            BuiltinPositionActuatorCfg(
                target_names_expr=(f"^{jn}$",),
                stiffness=float(kp),
                damping=float(kd),
                effort_limit=float(tau),
                armature=float(arm),
            )
        )

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(entry.stand_root_z)),
            joint_pos=init_jpos,
            joint_vel={".*": 0.0},
        ),
        spec_fn=_spec_fn,
        articulation=EntityArticulationInfoCfg(
            actuators=tuple(actuators),
            soft_joint_pos_limit_factor=soft_joint_pos_limit_factor,
        ),
    )
