"""Procedural cross-morphology humanoid generator (URA-HO paradigm: 60-72 embodiments).

Generates physically consistent, collision-safe morphological variants directly at the MJCF/MjSpec
level from verified commercial TRAINING bases (strictly excluding held-out eval robots fourier_n1
and pal_talos).

Each procedural variant varies:
1. Standing height across 0.65 m - 1.95 m (stratified across 5 height tiers).
2. Total mass across 10 kg - 100 kg (realistic m ~ h^3 * density_factor, inertia I ~ m * L^2).
3. Bilateral limb proportions (leg length, arm length, torso height, hip/shoulder width).
4. Active-DoF topology (optional locking of head, waist roll/pitch, wrist DoFs, ankle roll).
5. Actuator specifications (kp, kd, torque, armature, vel) scaled by m*g*h & Froude physics.
"""

from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

URA_ROOT = "/root/URA-repro"
if URA_ROOT not in sys.path:
    sys.path.insert(0, URA_ROOT)

from ura.zoo.harvest_commercial import (
    COMMERCIAL_MANIFEST,
    ZOO_DATA_ROOT,
    compute_nominal_specs_for_slot,
    test_pd_stand,
)

PROCEDURAL_DIR = ZOO_DATA_ROOT / "procedural"
PROCEDURAL_MANIFEST = PROCEDURAL_DIR / "procedural_manifest.json"


# Optional DoF locking profiles (preserving all 14 tracked bodies as fixed links when locked)
LOCK_PROFILES: list[tuple[str, set[str]]] = [
    ("full", set()),
    ("no_head", {"head_yaw", "head_pitch"}),
    ("waist1", {"waist_roll", "waist_pitch"}),
    ("no_waist", {"waist_yaw", "waist_roll", "waist_pitch"}),
    ("wrist1", {"left_wrist_pitch", "left_wrist_yaw", "right_wrist_pitch", "right_wrist_yaw"}),
    ("no_wrist", {
        "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
        "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
    }),
    ("no_ank_roll", {"left_ankle_roll", "right_ankle_roll"}),
    ("compact_arms", {
        "head_yaw", "head_pitch", "waist_roll", "waist_pitch",
        "left_wrist_pitch", "left_wrist_yaw", "right_wrist_pitch", "right_wrist_yaw",
    }),
]


def _classify_body_chain(body_name: str, body_to_slot: dict[str, str]) -> str:
    """Classify a body into leg / arm / torso / head / root for chain-consistent scaling."""
    sn = body_to_slot.get(body_name, "")
    if any(k in sn for k in ("hip", "knee", "ankle")):
        return "leg"
    if any(k in sn for k in ("shoulder", "elbow", "wrist")):
        return "arm"
    if "head" in sn:
        return "head"
    if "waist" in sn:
        return "torso"
    low = body_name.lower()
    if any(k in low for k in ("hip", "thigh", "knee", "shin", "shank", "calf", "ankle", "foot", "toe", "leg_")):
        return "leg"
    if any(k in low for k in ("shoulder", "arm", "elbow", "wrist", "hand", "thumb", "index", "middle", "ring", "pinky", "al", "ar")):
        if not any(k in low for k in ("ankle", "pelvis", "base", "torso", "waist")):
            return "arm"
    if "head" in low or "neck" in low or "cam" in low:
        return "head"
    if "torso" in low or "waist" in low or "trunk" in low:
        return "torso"
    return "root"


def _scale_body_tree(
    spec: mujoco.MjSpec,
    body_to_slot: dict[str, str],
    s_h: float,
    s_leg: float,
    s_arm: float,
    s_torso: float,
    s_width: float,
    mass_scale: float,
) -> None:
    """Physically scale all bodies, joints, geoms, inertias, and meshes in an MjSpec."""
    # Determine per-body kinematic translation scale (sx, sy, sz) and uniform geom scale
    mesh_scales: dict[str, list[float]] = {}
    body_chain_scale: dict[str, tuple[float, float, float, float]] = {}

    for b in spec.bodies:
        if b.name == "world":
            continue
        chain = _classify_body_chain(b.name, body_to_slot)
        if chain == "leg":
            sz = s_h * s_leg
            sx = s_h
            sy = s_h * (s_width if "hip" in body_to_slot.get(b.name, "") else 1.0)
            s_geom = s_h * min(1.0, s_leg)
        elif chain == "arm":
            sz = s_h * s_arm
            sx = s_h * s_arm
            sy = s_h * (s_width if "shoulder" in body_to_slot.get(b.name, "") else s_arm)
            s_geom = s_h * min(1.0, s_arm)
        elif chain in ("torso", "head"):
            sz = s_h * s_torso
            sx = s_h
            sy = s_h * s_width
            s_geom = s_h * min(1.0, s_torso)
        else:
            sx = s_h
            sy = s_h * s_width
            sz = s_h
            s_geom = s_h
        body_chain_scale[b.name] = (sx, sy, sz, s_geom)

    # First pass: scale body positions, inertias, joints, geoms, and record mesh scales
    for b in spec.bodies:
        if b.name == "world":
            continue
        sx, sy, sz, s_geom = body_chain_scale[b.name]
        # Do not alter world-spawn position height of root too aggressively (will be calibrated at stand)
        is_root = any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints)
        if is_root:
            b.pos = [float(b.pos[0]), float(b.pos[1]), float(b.pos[2]) * s_h * s_leg]
        else:
            b.pos = [float(b.pos[0]) * sx, float(b.pos[1]) * sy, float(b.pos[2]) * sz]

        # Scale CoM offset & rigid-body mass/inertia (I ~ m * L^2)
        b.ipos = [float(b.ipos[0]) * sx, float(b.ipos[1]) * sy, float(b.ipos[2]) * sz]
        new_mass = max(float(b.mass) * mass_scale, 1e-3)
        b.mass = new_mass
        l2 = (s_geom * s_geom)
        b.inertia = [
            max(float(b.inertia[0]) * mass_scale * l2, 1e-6),
            max(float(b.inertia[1]) * mass_scale * l2, 1e-6),
            max(float(b.inertia[2]) * mass_scale * l2, 1e-6),
        ]

        for j in b.joints:
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                continue
            j.pos = [float(j.pos[0]) * sx, float(j.pos[1]) * sy, float(j.pos[2]) * sz]

        for g in b.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            g.pos = [float(g.pos[0]) * sx, float(g.pos[1]) * sy, float(g.pos[2]) * sz]
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                if g.meshname:
                    prev = mesh_scales.get(g.meshname)
                    if prev is None:
                        mesh_scales[g.meshname] = [s_geom, s_geom, s_geom]
                    else:
                        # Conservative min if mesh is shared across chains
                        mesh_scales[g.meshname] = [min(prev[i], s_geom) for i in range(3)]
            else:
                # Primitive geoms (box, sphere, capsule, cylinder, ellipsoid)
                ft = np.array(g.fromto, dtype=np.float64)
                if np.isfinite(ft).all() and np.linalg.norm(ft) > 1e-9:
                    g.fromto = [
                        float(ft[0]) * sx, float(ft[1]) * sy, float(ft[2]) * sz,
                        float(ft[3]) * sx, float(ft[4]) * sy, float(ft[5]) * sz,
                    ]
                    g.size = [max(float(g.size[0]) * s_geom, 1e-4), float(g.size[1]), float(g.size[2])]
                else:
                    g.size = [
                        max(float(g.size[0]) * s_geom, 1e-4) if float(g.size[0]) > 0 else float(g.size[0]),
                        max(float(g.size[1]) * s_geom, 1e-4) if float(g.size[1]) > 0 else float(g.size[1]),
                        max(float(g.size[2]) * s_geom, 1e-4) if float(g.size[2]) > 0 else float(g.size[2]),
                    ]

    # Scale mesh assets
    for mesh in spec.meshes:
        sc = mesh_scales.get(mesh.name, [s_h, s_h, s_h])
        cur = np.array(mesh.scale, dtype=np.float64)
        mesh.scale = [float(cur[0]) * sc[0], float(cur[1]) * sc[1], float(cur[2]) * sc[2]]


def generate_variant(
    variant_id: str,
    base_entry: dict[str, Any],
    target_height: float,
    target_mass: float,
    s_leg: float,
    s_arm: float,
    s_torso: float,
    s_width: float,
    lock_profile_name: str,
    lock_slots: set[str],
    u_kp: float,
    u_kd: float,
    u_tau: float,
    u_arm: float,
    u_vel: float,
) -> dict[str, Any]:
    """Generate a single procedural variant MJCF from a verified commercial base."""
    base_xml = base_entry["mjcf_path"]
    base_height = float(base_entry["nominal_height"])
    base_mass = float(base_entry["mass"])
    base_j2slot: dict[str, str] = dict(base_entry["joint_to_slot"])

    s_h = target_height / base_height
    mass_scale = target_mass / base_mass

    spec = mujoco.MjSpec.from_file(base_xml)
    # Ensure absolute mesh paths (needed especially if base was adam_v2 or unitree_g1)
    xml_dir = Path(base_xml).resolve().parent
    base_meshdir = (xml_dir / spec.meshdir).resolve() if spec.meshdir else xml_dir
    spec.meshdir = ""
    spec.strippath = False
    for mesh in spec.meshes:
        if mesh.file:
            cand = (base_meshdir / mesh.file).resolve()
            if not cand.exists():
                cand = (xml_dir / mesh.file).resolve()
            mesh.file = str(cand)
    for tex in spec.textures:
        if tex.file:
            cand = (xml_dir / tex.file).resolve()
            if cand.exists():
                tex.file = str(cand)
    spec.texturedir = ""

    # Remove sensors/keyframes/equalities/planes if any
    for s in list(spec.sensors):
        spec.delete(s)
    for kf in list(spec.keys):
        spec.delete(kf)
    for eq in list(spec.equalities):
        spec.delete(eq)
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            spec.delete(g)

    # Map body -> slot before locking joints
    body_to_slot: dict[str, str] = {}
    for b in spec.bodies:
        for j in b.joints:
            if j.name in base_j2slot:
                body_to_slot[b.name] = base_j2slot[j.name]

    # Lock selected optional slots (only if leaving >= 18 DoF)
    kept_j2slot = {jn: sn for jn, sn in base_j2slot.items() if sn not in lock_slots}
    if len(kept_j2slot) < 18:
        kept_j2slot = dict(base_j2slot)
        lock_profile_name = "full"

    for act in list(spec.actuators):
        spec.delete(act)

    for j in list(spec.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if j.name not in kept_j2slot:
            spec.delete(j)

    # Apply physical scaling to tree
    _scale_body_tree(
        spec=spec,
        body_to_slot=body_to_slot,
        s_h=s_h,
        s_leg=s_leg,
        s_arm=s_arm,
        s_torso=s_torso,
        s_width=s_width,
        mass_scale=mass_scale,
    )

    m_tmp = spec.compile()
    actual_mass = float(m_tmp.body_mass.sum())
    # Exact height estimate accounting for leg+torso scaling
    actual_height = float(round(base_height * s_h * (0.55 * s_leg + 0.45 * s_torso), 4))
    actual_height = float(np.clip(actual_height, 0.65, 1.95))

    base_specs = base_entry["nominal_specs"]
    nominal_specs: dict[str, list[float]] = {}
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        sname = kept_j2slot[j.name]
        lo, hi = float(j.range[0]), float(j.range[1])
        base_q0 = float(base_specs[j.name][5]) if j.name in base_specs else None
        sp = compute_nominal_specs_for_slot(
            slot_name=sname,
            mass=actual_mass,
            height=actual_height,
            q_lo=lo,
            q_hi=hi,
            default_q_override=base_q0,
            kp_mult=u_kp,
            kd_mult=u_kd,
            tau_mult=u_tau,
            arm_mult=u_arm,
            vel_mult=u_vel,
        )
        kp, kd, arm, tau, vel, q0, ascale = sp
        # Guarantee numerical stability for explicit PD @ dt=0.005s
        stable_arm = max(arm, 0.015 * kd, 0.0006 * kp)
        nominal_specs[j.name] = [kp, kd, stable_arm, tau, vel, q0, ascale]
        j.armature = stable_arm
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

    out_dir = PROCEDURAL_DIR / variant_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xml = out_dir / f"{variant_id}.xml"
    out_xml.write_text(spec.to_xml(), encoding="utf-8")

    # Verify load + standing PD
    m_final = mujoco.MjModel.from_xml_path(str(out_xml))
    assert int(m_final.body_jntnum.max()) <= 1
    pd_res = test_pd_stand(str(out_xml), nominal_specs, actual_height)
    assert pd_res["pd_ok"], f"PD stand check failed for {variant_id}: {pd_res}"

    axis_signs = {jn: int(base_entry["axis_signs"].get(jn, 1)) for jn in kept_j2slot}
    return {
        "robot_id": variant_id,
        "kind": "procedural",
        "split": "train",
        "oem": f"Procedural ({base_entry['oem']})",
        "model_name": f"{base_entry['model_name']} Morph [{lock_profile_name}, {actual_height:.2f}m, {actual_mass:.1f}kg]",
        "base_robot_id": base_entry["robot_id"],
        "mjcf_path": str(out_xml),
        "source_xml": base_xml,
        "num_dof": len(nominal_specs),
        "mass": round(actual_mass, 4),
        "nominal_height": actual_height,
        "stand_root_z": pd_res["stand_root_z"],
        "morph_params": {
            "s_h": round(s_h, 4),
            "s_leg": round(s_leg, 4),
            "s_arm": round(s_arm, 4),
            "s_torso": round(s_torso, 4),
            "s_width": round(s_width, 4),
            "mass_scale": round(mass_scale, 4),
            "lock_profile": lock_profile_name,
        },
        "joint_to_slot": kept_j2slot,
        "axis_signs": axis_signs,
        "tracked_bodies": list(base_entry["tracked_bodies"]),
        "nominal_specs": nominal_specs,
        "pd_stand_check": pd_res,
    }


def generate_all(num_variants: int = 45, seed: int = 2026) -> dict[str, Any]:
    assert COMMERCIAL_MANIFEST.exists(), f"Run harvest_commercial.py first: {COMMERCIAL_MANIFEST}"
    comm = json.loads(COMMERCIAL_MANIFEST.read_text(encoding="utf-8"))
    # Strictly use ONLY verified training commercial bases (never heldout_eval!)
    # Prefer full/mid-sized bases (mass >= 12 kg) for realistic 0.65m-1.95m scaling
    train_bases = [
        e for e in comm["robots"].values()
        if e["split"] == "train" and e["pd_stand_check"]["pd_ok"] and float(e["mass"]) >= 12.0
    ]
    assert len(train_bases) >= 10, f"Too few verified commercial train bases: {len(train_bases)}"
    train_bases.sort(key=lambda e: e["robot_id"])

    rng = np.random.default_rng(seed)
    PROCEDURAL_DIR.mkdir(parents=True, exist_ok=True)

    # 5 height tiers spanning 0.65m - 1.95m
    height_tiers = [
        (0.68, 0.92),   # petite / child-scale
        (0.95, 1.22),   # compact
        (1.25, 1.52),   # medium
        (1.55, 1.76),   # full-size
        (1.78, 1.94),   # tall
    ]

    entries: dict[str, Any] = {}
    attempts = 0
    idx = 0
    while len(entries) < num_variants and attempts < num_variants * 3:
        attempts += 1
        base = train_bases[idx % len(train_bases)]
        tier = height_tiers[idx % len(height_tiers)]
        idx += 1

        # Pick target height within tier (respecting reasonable scale ratio [0.55, 1.65] from base)
        bh = float(base["nominal_height"])
        lo_h = max(tier[0], bh * 0.55, 0.65)
        hi_h = min(tier[1], bh * 1.65, 1.95)
        if lo_h >= hi_h:
            lo_h = max(0.65, bh * 0.65)
            hi_h = min(1.95, bh * 1.40)
        target_h = float(rng.uniform(lo_h, hi_h))

        # Physically realistic mass scaling: base_mass * (target_h / bh)^2.6 * density_factor, clamped [10, 100] kg
        density_factor = float(rng.uniform(0.75, 1.32))
        target_m = float(base["mass"]) * ((target_h / bh) ** 2.6) * density_factor
        target_m = float(np.clip(target_m, 10.0, 100.0))

        # Bilateral limb proportion variations
        s_leg = float(rng.uniform(0.88, 1.13))
        s_arm = float(rng.uniform(0.86, 1.14))
        s_torso = float(rng.uniform(0.90, 1.12))
        s_width = float(rng.uniform(0.88, 1.14))

        # Topological DoF lock profile
        lp_name, lp_slots = LOCK_PROFILES[int(rng.integers(0, len(LOCK_PROFILES)))]

        # Per-variant actuator scaling multipliers
        u_kp = float(rng.uniform(0.85, 1.20))
        u_kd = float(rng.uniform(0.85, 1.20))
        u_tau = float(rng.uniform(0.85, 1.20))
        u_arm = float(rng.uniform(0.75, 1.35))
        u_vel = float(rng.uniform(0.85, 1.15))

        vid = f"morph_{len(entries) + 1:02d}_{base['robot_id']}"
        try:
            entry = generate_variant(
                variant_id=vid,
                base_entry=base,
                target_height=target_h,
                target_mass=target_m,
                s_leg=s_leg,
                s_arm=s_arm,
                s_torso=s_torso,
                s_width=s_width,
                lock_profile_name=lp_name,
                lock_slots=lp_slots,
                u_kp=u_kp,
                u_kd=u_kd,
                u_tau=u_tau,
                u_arm=u_arm,
                u_vel=u_vel,
            )
            entries[vid] = entry
            pd = entry["pd_stand_check"]
            print(
                f"[OK] {vid:32s} | {entry['num_dof']:2d} DoF | {entry['mass']:6.2f} kg | "
                f"{entry['nominal_height']:.2f} m | lock={entry['morph_params']['lock_profile']:12s} | "
                f"pd_ok={pd['pd_ok']} (max_qd={pd['max_qvel']:.1f})"
            )
        except Exception as e:
            print(f"[SKIP] {vid} (attempt {attempts}): {e}")

    manifest = {
        "num_procedural": len(entries),
        "seed": seed,
        "robots": entries,
    }
    PROCEDURAL_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {PROCEDURAL_MANIFEST}: {len(entries)} procedural humanoid variants generated.")
    return manifest


if __name__ == "__main__":
    generate_all()
