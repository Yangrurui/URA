"""Exact evaluation metrics following SPEC.md Section 7.3 (URA arXiv:2612.29055).

Metrics computed per clip and aggregated across suites:
- success:         bool (completed full clip without fall AND max_{t,b} ||p_b - p_ref_aligned|| <= 0.5 * r)
- fell:            bool (triggered fall/termination criterion)
- completion:      float in [0, 1] (alive_steps / total_steps)
- mpjpe_cm:        Local MPJPE (cm), pelvis translation & yaw removed per frame, 13 non-root bodies
- g_mpjpe_cm:      Global G-MPJPE (cm), reference xy & yaw aligned ONLY at frame 0, 14 bodies
- g_mpjpe_p95_cm:  95th percentile over frames of per-frame 14-body global error (cm)
- joint_mae_rad:   Joint angle MAE (rad) over active joints
- joint_rmse_rad:  Joint angle RMSE (rad) over active joints
- root_height_mae_cm: |z_pelvis - z_ref| MAE (cm)
- root_yaw_mae_deg:   |wrap(yaw - yaw_ref)| MAE (deg)
- ee_err_cm:       Local End-Effector MPJPE (cm) over 4 end-effectors (L/R wrists + L/R ankles)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import torch

from ..interfaces import (
    END_EFFECTOR_BODY_INDICES,
    mv3,
    rot_z,
    wrap_angle,
    yaw_angle_from_quat,
)


@dataclass
class EpisodeMetrics:
    clip_id: str
    suite: str
    total_steps: int
    alive_steps: int
    success: bool
    fell: bool
    completion: float
    max_global_err_m: float
    mpjpe_cm: float
    g_mpjpe_cm: float
    g_mpjpe_p95_cm: float
    joint_mae_rad: float
    joint_rmse_rad: float
    root_height_mae_cm: float
    root_yaw_mae_deg: float
    ee_err_cm: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SuiteMetrics:
    suite: str
    num_clips: int
    success_rate_pct: float
    fall_rate_pct: float
    completion_pct: float
    mpjpe_cm: float
    g_mpjpe_cm: float
    g_mpjpe_p95_cm: float
    joint_mae_rad: float
    joint_rmse_rad: float
    root_height_mae_cm: float
    root_yaw_mae_deg: float
    ee_err_cm: float
    per_clip: list[EpisodeMetrics]

    def summary_dict(self) -> dict:
        d = asdict(self)
        d.pop("per_clip", None)
        return d


def tracking_errors(r_bp, ref_bp, r_qroot, ref_qroot):
    """Use the same frame-zero alignment in offline scores and rendered overlays."""
    # 1) Global alignment at frame 0 ONLY (horizontal pelvis xy + yaw)
    r_yaw = yaw_angle_from_quat(r_qroot)
    ref_yaw = yaw_angle_from_quat(ref_qroot)
    dyaw0 = r_yaw[0] - ref_yaw[0]
    R_align = rot_z(dyaw0)  # (3, 3)

    ref_p0_xy = torch.nn.functional.pad(ref_bp[0, 0, :2], (0, 1))
    r_p0_xy = torch.nn.functional.pad(r_bp[0, 0, :2], (0, 1))
    ref_bp_aligned = r_p0_xy[None, None, :] + mv3(R_align[None, None, :, :], ref_bp - ref_p0_xy[None, None, :])
    ref_yaw_aligned = ref_yaw + dyaw0

    global_err_tb = torch.linalg.norm(r_bp - ref_bp_aligned, dim=-1)  # (Ta, 14) in meters
    # 2) Local MPJPE (pelvis translation & yaw removed per frame; 13 non-root bodies)
    R_r_inv = rot_z(-r_yaw)      # (Ta, 3, 3)
    R_ref_inv = rot_z(-ref_yaw)  # (Ta, 3, 3)
    r_local = mv3(R_r_inv.unsqueeze(1), r_bp - r_bp[:, 0:1, :])
    ref_local = mv3(R_ref_inv.unsqueeze(1), ref_bp - ref_bp[:, 0:1, :])
    local_err_tb = torch.linalg.norm(r_local - ref_local, dim=-1)  # (Ta, 14)
    return ref_bp_aligned, global_err_tb, local_err_tb, r_yaw, ref_yaw_aligned


def _alive_prefix(alive, limit):
    count = int(alive.sum().item())
    if alive.ndim != 1 or not 0 < count <= limit or not alive[:count].all():
        raise ValueError("Scoring requires a nonempty alive prefix within the transition budget")
    return count


def compute_episode_metrics(
    clip_id: str,
    suite: str,
    robot_body_pos: torch.Tensor,   # (T, 14, 3) world positions (pelvis at idx 0)
    ref_body_pos: torch.Tensor,     # (T, 14, 3) world positions (pelvis at idx 0)
    robot_root_quat: torch.Tensor,  # (T, 4) wxyz
    ref_root_quat: torch.Tensor,    # (T, 4) wxyz
    robot_q: torch.Tensor,          # (T, J) or (T, 31)
    ref_q: torch.Tensor,            # (T, J) or (T, 31)
    alive_mask: torch.Tensor,       # (T,) bool — True for frames evaluated before termination
    fell: bool,
    length_scale: float = 1.0,
    slot_mask: torch.Tensor | None = None,
    clip_total_steps: int | None = None,
) -> EpisodeMetrics:
    """Compute exact SPEC.md Section 7.3 metrics for one clip rollout."""
    T = int(clip_total_steps if clip_total_steps is not None else robot_body_pos.shape[0])
    alive = alive_mask.bool()
    alive_steps = _alive_prefix(alive, T)

    r_bp = robot_body_pos[alive]     # (Ta, 14, 3)
    ref_bp = ref_body_pos[alive]     # (Ta, 14, 3)
    r_qroot = robot_root_quat[alive] # (Ta, 4)
    ref_qroot = ref_root_quat[alive] # (Ta, 4)
    r_j = robot_q[alive]             # (Ta, D)
    ref_j = ref_q[alive]             # (Ta, D)

    _, global_err_tb, local_err_tb, r_yaw, ref_yaw_aligned = tracking_errors(r_bp, ref_bp, r_qroot, ref_qroot)
    max_global_err_m = float(global_err_tb.max().item())
    per_frame_g = global_err_tb.mean(dim=-1)  # (Ta,)
    g_mpjpe_cm = float(per_frame_g.mean().item() * 100.0)
    g_mpjpe_p95_cm = float(torch.quantile(per_frame_g, 0.95).item() * 100.0)

    mpjpe_cm = float(local_err_tb[:, 1:].mean().item() * 100.0)  # 13 non-root bodies
    ee_idx = list(END_EFFECTOR_BODY_INDICES)
    ee_err_cm = float(local_err_tb[:, ee_idx].mean().item() * 100.0)

    # 3) Joint MAE & RMSE over active joints
    dq = r_j - ref_j
    if slot_mask is not None:
        active = slot_mask.to(dq.device) > 0.5
        dq = dq[:, active]
    if dq.shape[-1] == 0:
        raise ValueError("Joint metrics require an active joint")
    joint_mae_rad = float(dq.abs().mean().item())
    joint_rmse_rad = float(torch.sqrt((dq * dq).mean()).item())

    # 4) Root height MAE (cm) & Root yaw MAE (deg)
    root_height_mae_cm = float((r_bp[:, 0, 2] - ref_bp[:, 0, 2]).abs().mean().item() * 100.0)
    yaw_err = wrap_angle(r_yaw - ref_yaw_aligned).abs()
    root_yaw_mae_deg = float(yaw_err.mean().item() * (180.0 / math.pi))

    # 5) Success & completion (URA SPEC.md §7.3: completed clip, no fall, max global err <= 0.5 * r)
    completion = alive_steps / T
    thresh_m = 0.5 * float(length_scale)
    success = (not fell) and alive_steps == T and max_global_err_m <= thresh_m

    return EpisodeMetrics(
        clip_id=clip_id,
        suite=suite,
        total_steps=T,
        alive_steps=alive_steps,
        success=success,
        fell=bool(fell),
        completion=completion,
        max_global_err_m=max_global_err_m,
        mpjpe_cm=mpjpe_cm,
        g_mpjpe_cm=g_mpjpe_cm,
        g_mpjpe_p95_cm=g_mpjpe_p95_cm,
        joint_mae_rad=joint_mae_rad,
        joint_rmse_rad=joint_rmse_rad,
        root_height_mae_cm=root_height_mae_cm,
        root_yaw_mae_deg=root_yaw_mae_deg,
        ee_err_cm=ee_err_cm,
    )


def aggregate_suite_metrics(suite: str, episodes: Sequence[EpisodeMetrics]) -> SuiteMetrics:
    n = len(episodes)
    assert n > 0, "Cannot aggregate empty episode list"
    mean = lambda fn: float(sum(fn(e) for e in episodes) / n)  # noqa: E731
    return SuiteMetrics(
        suite=suite,
        num_clips=n,
        success_rate_pct=mean(lambda e: 100.0 if e.success else 0.0),
        fall_rate_pct=mean(lambda e: 100.0 if e.fell else 0.0),
        completion_pct=mean(lambda e: e.completion * 100.0),
        mpjpe_cm=mean(lambda e: e.mpjpe_cm),
        g_mpjpe_cm=mean(lambda e: e.g_mpjpe_cm),
        g_mpjpe_p95_cm=mean(lambda e: e.g_mpjpe_p95_cm),
        joint_mae_rad=mean(lambda e: e.joint_mae_rad),
        joint_rmse_rad=mean(lambda e: e.joint_rmse_rad),
        root_height_mae_cm=mean(lambda e: e.root_height_mae_cm),
        root_yaw_mae_deg=mean(lambda e: e.root_yaw_mae_deg),
        ee_err_cm=mean(lambda e: e.ee_err_cm),
        per_clip=list(episodes),
    )
