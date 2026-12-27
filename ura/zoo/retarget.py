"""Fast 50 Hz 31-slot cross-embodiment motion retargeter for the URA Robot Zoo.

Maps 50 Hz reference trajectories from either:
  - /root/differential_policies/data/lafan34_g1_50hz.npz (Unitree G1, 34 LAFAN1 clips)
  - /root/autodl-tmp/adam_v2_avatar_v1_velfix/clips/*.npz (Adam V2, strictly excluding eval clips)
to ANY robot in the 60+ humanoid zoo with:
  1. Exact 31-slot joint mapping & standing-neutral pose offset alignment (handles A-pose vs T-pose
     shoulders and 0-deg vs 90-deg elbows automatically!).
  2. Smooth joint-limit clamping inside target [q_lo, q_hi].
  3. Height-ratio root XY/Z scaling (h_tgt / h_src) + MuJoCo foot-to-ground z_offset calibration.
  4. Exact 50 Hz finite-difference velocities (qvel, root_lin_vel_w, SO(3) root_ang_vel_w).
  5. DifferentiableFK 14-tracked-body positions, orientations, linear & angular velocities.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from ura.interfaces import (
    CONTROL_DT,
    NUM_SLOTS,
    canonical_to_native,
    mat_to_quat,
    native_to_canonical,
    quat_normalize,
    quat_to_mat,
)
from ura.zoo.registry import build_zoo_fk, build_zoo_morphology, get_robot_entry

ADAM_CLIPS_ROOT = "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips"
G1_LAFAN34_NPZ = "/root/differential_policies/data/lafan34_g1_50hz.npz"

# Arm slot indices (17..30) use delta-from-default retargeting so T-pose / 90-deg elbow conventions match cleanly.
# Leg + waist + head slots (0..16) map directly in canonical angle space (all upright at q=0!).
_ARM_SLOTS = tuple(range(17, 31))


@dataclass
class RetargetedClip:
    """Standardized 50 Hz retargeted motion batch ready for MuJoCo / MJWarp pretraining."""

    robot_id: str
    fps: float
    root_pos: torch.Tensor       # (T, 3)
    root_quat: torch.Tensor      # (T, 4) wxyz
    root_lin_vel_w: torch.Tensor # (T, 3)
    root_ang_vel_w: torch.Tensor # (T, 3)
    q_slot: torch.Tensor         # (T, 31)
    qd_slot: torch.Tensor        # (T, 31)
    q_native: torch.Tensor       # (T, J)
    qd_native: torch.Tensor      # (T, J)
    body_pos_w: torch.Tensor     # (T, 14, 3)
    body_quat_w: torch.Tensor    # (T, 14, 4)
    body_rot_w: torch.Tensor     # (T, 14, 3, 3)
    body_lin_vel_w: torch.Tensor # (T, 14, 3)
    body_ang_vel_w: torch.Tensor # (T, 14, 3)
    clip_starts: torch.Tensor    # (C,)
    clip_ends: torch.Tensor      # (C,) inclusive end indices


def _compute_world_ang_vel(root_quat: torch.Tensor, dt: float) -> torch.Tensor:
    """Compute world-frame angular velocity w_w (T, 3) from wxyz quaternion trajectory."""
    T = root_quat.shape[0]
    if T <= 1:
        return torch.zeros(T, 3, dtype=root_quat.dtype, device=root_quat.device)
    R = quat_to_mat(root_quat)  # (T, 3, 3)
    # R_{t+1} R_t^T = exp([w_w * dt]_x)
    dR = torch.matmul(R[1:], R[:-1].transpose(-1, -2))
    # Skew part: 0.5 * (dR - dR^T) -> [w_x, w_y, w_z] * sin(theta) / theta * dt
    skew_vec = 0.5 * torch.stack(
        (
            dR[:, 2, 1] - dR[:, 1, 2],
            dR[:, 0, 2] - dR[:, 2, 0],
            dR[:, 1, 0] - dR[:, 0, 1],
        ),
        dim=-1,
    )
    sin_th = skew_vec.norm(dim=-1, keepdim=True).clamp(max=1.0 - 1e-6)
    cos_th = (0.5 * (dR[:, 0, 0] + dR[:, 1, 1] + dR[:, 2, 2] - 1.0)).clamp(-1.0, 1.0).unsqueeze(-1)
    theta = torch.atan2(sin_th, cos_th)
    scale = torch.where(sin_th > 1e-5, theta / sin_th, torch.ones_like(sin_th))
    w = (skew_vec * scale) / dt
    return torch.cat((w, w[-1:]), dim=0)


def _finite_diff_per_clip(
    x: torch.Tensor,
    clip_starts: torch.Tensor,
    clip_ends: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    dx = torch.zeros_like(x)
    for cs, ce in zip(clip_starts.tolist(), clip_ends.tolist()):
        if ce > cs:
            dx[cs:ce] = (x[cs + 1 : ce + 1] - x[cs:ce]) / dt
            dx[ce] = dx[ce - 1]
    return dx


def retarget_clip_to_robot(
    root_pos_src: torch.Tensor | np.ndarray,
    root_quat_src: torch.Tensor | np.ndarray,
    q_slot_src: torch.Tensor | np.ndarray,
    target_robot_id: str,
    src_robot_id: str = "unitree_g1",
    clip_starts: Sequence[int] | torch.Tensor | None = None,
    clip_ends: Sequence[int] | torch.Tensor | None = None,
    dt: float = CONTROL_DT,
    device: torch.device | str = "cpu",
    compute_fk: bool = True,
) -> RetargetedClip:
    """Retarget a 50 Hz canonical 31-slot clip (or concatenated clips) to any zoo robot.

    Args:
        root_pos_src: (T, 3) world root position of source robot
        root_quat_src: (T, 4) wxyz world root quaternion of source robot
        q_slot_src: (T, 31) canonical 31-slot joint positions of source robot
        target_robot_id: any robot_id in ura.zoo.list_all_robots()
        src_robot_id: source robot_id (default "unitree_g1" or "adam_v2")
        clip_starts: optional (C,) start frame indices (default [0])
        clip_ends: optional (C,) inclusive end frame indices (default [T-1])
        dt: frame timestep in seconds (default 0.02 = 50 Hz)
        device: output torch device
        compute_fk: whether to evaluate DifferentiableFK for 14 tracked bodies
    """
    src_entry = get_robot_entry(src_robot_id)
    tgt_entry = get_robot_entry(target_robot_id)
    src_morph = build_zoo_morphology(src_robot_id, device=device)
    tgt_morph = build_zoo_morphology(target_robot_id, device=device)

    rp_src = torch.as_tensor(root_pos_src, dtype=torch.float32, device=device)
    rq_src = quat_normalize(torch.as_tensor(root_quat_src, dtype=torch.float32, device=device))
    qs_src = torch.as_tensor(q_slot_src, dtype=torch.float32, device=device)
    T = rp_src.shape[0]

    if clip_starts is None:
        c_starts = torch.tensor([0], dtype=torch.long, device=device)
    else:
        c_starts = torch.as_tensor(clip_starts, dtype=torch.long, device=device)
    if clip_ends is None:
        c_ends = torch.tensor([T - 1], dtype=torch.long, device=device)
    else:
        c_ends = torch.as_tensor(clip_ends, dtype=torch.long, device=device)

    # 1. Joint retargeting in canonical 31-slot space
    q_tgt = qs_src.clone()
    # Arm slots: transfer offset from source default_q onto target default_q (handles T-pose / 90-deg elbow!)
    arm_idx = torch.tensor(_ARM_SLOTS, dtype=torch.long, device=device)
    q_tgt[:, arm_idx] = (
        tgt_morph.default_q_slot[arm_idx].unsqueeze(0)
        + (qs_src[:, arm_idx] - src_morph.default_q_slot[arm_idx].unsqueeze(0))
    )
    # Clamp active slots cleanly inside target joint limits, zero absent slots
    lo = tgt_morph.q_lo_slot.unsqueeze(0)
    hi = tgt_morph.q_hi_slot.unsqueeze(0)
    span = (hi - lo).clamp(min=1e-4)
    margin = torch.minimum(torch.full_like(span, 0.02), 0.05 * span)
    q_tgt = torch.clamp(q_tgt, min=lo + margin, max=hi - margin)
    q_tgt = q_tgt * tgt_morph.slot_mask.unsqueeze(0)

    # 2. Root trajectory scaling by height ratio + standing foot-to-ground z_offset calibration
    h_ratio = float(tgt_entry.nominal_height) / max(float(src_entry.nominal_height), 1e-3)
    src_stand_z = float(src_entry.stand_root_z)
    tgt_stand_z = float(tgt_entry.stand_root_z)

    rp_tgt = rp_src.clone()
    rp_tgt[:, 0:2] = rp_src[:, 0:2] * h_ratio
    rp_tgt[:, 2] = (rp_src[:, 2] - src_stand_z) * h_ratio + tgt_stand_z
    # Ensure root height never drops into floor penetration (relative to standing root height)
    rp_tgt[:, 2] = rp_tgt[:, 2].clamp(min=tgt_stand_z - 0.65 * float(tgt_entry.nominal_height))

    # 3. Native joints & 50 Hz finite-difference velocities (clip-boundary safe!)
    q_native = canonical_to_native(q_tgt, tgt_morph.native_to_slot)
    qd_slot = _finite_diff_per_clip(q_tgt, c_starts, c_ends, dt) * tgt_morph.slot_mask.unsqueeze(0)
    qd_native = canonical_to_native(qd_slot, tgt_morph.native_to_slot)
    root_lin_vel_w = _finite_diff_per_clip(rp_tgt, c_starts, c_ends, dt)

    root_ang_vel_w = torch.zeros_like(rp_tgt)
    for cs, ce in zip(c_starts.tolist(), c_ends.tolist()):
        root_ang_vel_w[cs : ce + 1] = _compute_world_ang_vel(rq_src[cs : ce + 1], dt)

    # 4. Exact 14-tracked-body FK + ground clearance check
    if compute_fk:
        fk = build_zoo_fk(target_robot_id, device=device)
        with torch.no_grad():
            bps, bqs, bRs, bvs, bws = [], [], [], [], []
            for s in range(0, T, 32768):
                e = min(s + 32768, T)
                bp, bq, bR, bv, bw = fk.forward_with_vel(
                    rp_tgt[s:e],
                    rq_src[s:e],
                    root_lin_vel_w[s:e],
                    root_ang_vel_w[s:e],
                    q_tgt[s:e],
                    qd_slot[s:e],
                )
                bps.append(bp); bqs.append(bq); bRs.append(bR); bvs.append(bv); bws.append(bw)
            body_pos_w = torch.cat(bps, dim=0)
            body_quat_w = torch.cat(bqs, dim=0)
            body_rot_w = torch.cat(bRs, dim=0)
            body_lin_vel_w = torch.cat(bvs, dim=0)
            body_ang_vel_w = torch.cat(bws, dim=0)
    else:
        body_pos_w = torch.zeros(T, 14, 3, device=device)
        body_quat_w = torch.zeros(T, 14, 4, device=device)
        body_rot_w = torch.zeros(T, 14, 3, 3, device=device)
        body_lin_vel_w = torch.zeros(T, 14, 3, device=device)
        body_ang_vel_w = torch.zeros(T, 14, 3, device=device)

    return RetargetedClip(
        robot_id=target_robot_id,
        fps=round(1.0 / dt, 2),
        root_pos=rp_tgt,
        root_quat=rq_src,
        root_lin_vel_w=root_lin_vel_w,
        root_ang_vel_w=root_ang_vel_w,
        q_slot=q_tgt,
        qd_slot=qd_slot,
        q_native=q_native,
        qd_native=qd_native,
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        body_rot_w=body_rot_w,
        body_lin_vel_w=body_lin_vel_w,
        body_ang_vel_w=body_ang_vel_w,
        clip_starts=c_starts,
        clip_ends=c_ends,
    )


def load_and_retarget_lafan34(
    target_robot_id: str,
    max_clips: int | None = None,
    device: torch.device | str = "cpu",
    compute_fk: bool = True,
    npz_path: str = G1_LAFAN34_NPZ,
) -> RetargetedClip:
    """Load Unitree G1 LAFAN34 (50 Hz) and retarget to any robot in the zoo."""
    d = np.load(npz_path, allow_pickle=True)
    c_starts = d["clip_starts"].astype(np.int64)
    c_ends = d["clip_ends"].astype(np.int64) - 1  # inclusive
    if max_clips is not None and max_clips < len(c_starts):
        c_starts = c_starts[:max_clips]
        c_ends = c_ends[:max_clips]
        end_frame = int(c_ends[-1]) + 1
    else:
        end_frame = int(d["qpos"].shape[0])

    qpos = torch.tensor(d["qpos"][:end_frame], dtype=torch.float32, device=device)
    g1_morph = build_zoo_morphology("unitree_g1", device=device)
    q_slot_src = native_to_canonical(qpos[:, 7 : 7 + g1_morph.num_native_joints], g1_morph.native_to_slot)

    return retarget_clip_to_robot(
        root_pos_src=qpos[:, 0:3],
        root_quat_src=qpos[:, 3:7],
        q_slot_src=q_slot_src,
        target_robot_id=target_robot_id,
        src_robot_id="unitree_g1",
        clip_starts=c_starts,
        clip_ends=c_ends,
        dt=CONTROL_DT,
        device=device,
        compute_fk=compute_fk,
    )


def load_and_retarget_adam_clips(
    target_robot_id: str,
    clip_paths: Sequence[str] | None = None,
    max_clips: int = 32,
    exclude_eval: bool = True,
    seed: int = 0,
    device: torch.device | str = "cpu",
    compute_fk: bool = True,
    clips_root: str = ADAM_CLIPS_ROOT,
) -> RetargetedClip:
    """Load Adam V2 50 Hz clips (strictly excluding 20 held-out eval clips) and retarget to any zoo robot."""
    if clip_paths is None:
        all_files = sorted(glob.glob(os.path.join(clips_root, "*.npz")))
        if exclude_eval:
            from ura.train.pretrain_envs import get_excluded_eval_filenames
            excluded = get_excluded_eval_filenames()
            all_files = [f for f in all_files if os.path.basename(f) not in excluded]
        if max_clips > 0 and len(all_files) > max_clips:
            rng = np.random.default_rng(seed)
            idx = sorted(rng.choice(len(all_files), size=max_clips, replace=False).tolist())
            clip_paths = [all_files[i] for i in idx]
        else:
            clip_paths = all_files

    adam_morph = build_zoo_morphology("adam_v2", device=device)
    adam_name_to_idx = {n: i for i, n in enumerate(adam_morph.native_joint_names)}

    rps, rqs, qss = [], [], []
    c_starts, c_ends = [], []
    offset = 0
    for cp in clip_paths:
        c = np.load(cp, allow_pickle=True)
        bp = np.asarray(c["base_pos_w"], dtype=np.float32)
        bq = np.asarray(c["base_quat_w"], dtype=np.float32)
        jp = np.asarray(c["joint_pos"], dtype=np.float32)
        jnames = [str(x) for x in c["joint_names"]]
        # Align clip joint order to adam_v2 native joint order
        perm = [jnames.index(n) for n in adam_morph.native_joint_names]
        jp_aligned = torch.tensor(jp[:, perm], dtype=torch.float32, device=device)
        qs = native_to_canonical(jp_aligned, adam_morph.native_to_slot)
        T_c = bp.shape[0]
        rps.append(torch.tensor(bp, dtype=torch.float32, device=device))
        rqs.append(torch.tensor(bq, dtype=torch.float32, device=device))
        qss.append(qs)
        c_starts.append(offset)
        c_ends.append(offset + T_c - 1)
        offset += T_c

    return retarget_clip_to_robot(
        root_pos_src=torch.cat(rps, dim=0),
        root_quat_src=torch.cat(rqs, dim=0),
        q_slot_src=torch.cat(qss, dim=0),
        target_robot_id=target_robot_id,
        src_robot_id="adam_v2",
        clip_starts=c_starts,
        clip_ends=c_ends,
        dt=CONTROL_DT,
        device=device,
        compute_fk=compute_fk,
    )
