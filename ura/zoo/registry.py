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
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import mujoco
import numpy as np
import torch

from ura.fk import DifferentiableFK
from ura.morphology import (
    RobotMorphology,
    ROBOT_REGISTRY,
    _from_spec,
    _sample_spec,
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
    if robot_id in ROBOT_REGISTRY:
        return build_base_morphology(robot_id, device, spec_scales, log_normal_noise_std, rng)
    return _from_spec(robot_id, vars(get_robot_entry(robot_id)), device, spec_scales, log_normal_noise_std, rng)


def sample_randomized_zoo_morphology(
    robot_id: str,
    device: torch.device | str = "cpu",
    log_normal_noise_std: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[RobotMorphology, dict[str, np.ndarray | float]]:
    """Sample a randomized nominal-spec morphology per URA Section 3.4 augmentation."""
    return _sample_spec(build_zoo_morphology, robot_id, device, log_normal_noise_std, rng)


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
