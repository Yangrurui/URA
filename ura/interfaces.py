"""Shared canonical interfaces, SO(3) math, WAVState, delta/integration, and history helpers.

Contract V1 (strictly aligned with SPEC.md and ura-core):
- 31 canonical joint slots (6 L-leg + 6 R-leg + 3 waist [yaw,roll,pitch] + 2 head + 7 L-arm + 7 R-arm)
- 14 canonical tracked bodies (pelvis, torso, L/R shoulder, L/R elbow, L/R wrist, L/R hip, L/R knee, L/R ankle)
- 68-D proprioceptive obs o_t = [q(31), qd(31), root_ang_vel_body(3), g_body(3)] where g_body = -R^T e_z
- 4-D base state token S_t = [z / r, v_heading / r]
- 74-D WM state delta = [dq(31), dqd(31), dv_heading(3), dw_body(3), dz(1), dxy_heading(2), drotvec_body(3)]
- Canonical action a_t (..., 31): radian offset relative to default_q (q_target = default_q + a_t), masked to 0 on absent slots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

CONTROL_DT: float = 0.02  # 50 Hz
NUM_SLOTS: int = 31
OBS_DIM: int = 68  # 31 + 31 + 3 + 3
HISTORY_STEP_DIM: int = 99  # 68 + 31
BASE_STATE_DIM: int = 4  # [z/r, v_heading/r]
DELTA_DIM: int = 74  # 31 + 31 + 3 + 3 + 1 + 2 + 3
STATE_VEC_DIM: int = 75  # 31 + 31 + 3 + 4 + 3 + 3
MORPH_SLOT_FEAT_DIM: int = 23
MORPH_GLOBAL_FEAT_DIM: int = 9
MORPH_DIM: int = NUM_SLOTS * MORPH_SLOT_FEAT_DIM + MORPH_GLOBAL_FEAT_DIM  # 722
NUM_TRACKED_BODIES: int = 14

SLOT_NAMES: tuple[str, ...] = (
    # 0..5: Left leg
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
    # 6..11: Right leg
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    # 12..14: Waist (canonical order: yaw, roll, pitch)
    "waist_yaw",
    "waist_roll",
    "waist_pitch",
    # 15..16: Head
    "head_yaw",
    "head_pitch",
    # 17..23: Left arm
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    # 24..30: Right arm
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)
SLOT_NAME_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(SLOT_NAMES)}

CHAIN_NAMES: tuple[str, ...] = ("left_leg", "right_leg", "waist", "left_arm", "right_arm", "head")
SLOT_CHAIN_IDX: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0,  # left_leg
    1, 1, 1, 1, 1, 1,  # right_leg
    2, 2, 2,           # waist
    5, 5,              # head
    3, 3, 3, 3, 3, 3, 3,  # left_arm
    4, 4, 4, 4, 4, 4, 4,  # right_arm
)
SLOT_CHAIN_DEPTH: tuple[float, ...] = (
    1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 6 / 6,
    1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 6 / 6,
    1 / 3, 2 / 3, 3 / 3,
    1 / 2, 2 / 2,
    1 / 7, 2 / 7, 3 / 7, 4 / 7, 5 / 7, 6 / 7, 7 / 7,
    1 / 7, 2 / 7, 3 / 7, 4 / 7, 5 / 7, 6 / 7, 7 / 7,
)

TRACKED_BODY_CANONICAL_NAMES: tuple[str, ...] = (
    "pelvis",
    "torso",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
END_EFFECTOR_BODY_INDICES: tuple[int, ...] = (6, 7, 12, 13)  # L/R wrist, L/R ankle

# History window layout for 50-step buffer indexed 0..49 representing [t-49 .. t]:
# H_old: 8 frames subsampled every 5 frames from earlier 40 steps [0, 5, 10, 15, 20, 25, 30, 35] -> offsets [-49..-14]
# H_recent: 10 most recent frames [40..49] -> offsets [-9..0]
HISTORY_OLD_INDICES: tuple[int, ...] = (0, 5, 10, 15, 20, 25, 30, 35)
HISTORY_RECENT_INDICES: tuple[int, ...] = (40, 41, 42, 43, 44, 45, 46, 47, 48, 49)
HISTORY_OLD_OFFSETS: tuple[int, ...] = (-49, -44, -39, -34, -29, -24, -19, -14)
HISTORY_RECENT_OFFSETS: tuple[int, ...] = (-9, -8, -7, -6, -5, -4, -3, -2, -1, 0)

# Reference future window: {0, 1, 2, 3, 4} U {u ~ U(5..33)}
REF_FIXED_OFFSETS: tuple[int, ...] = (0, 1, 2, 3, 4)
REF_RANDOM_MIN: int = 5
REF_RANDOM_MAX: int = 33
REF_NUM_FRAMES: int = 6


# ---------------------------------------------------------------------------
# Pure PyTorch differentiable SO(3) / quaternion math (wxyz convention)
# ---------------------------------------------------------------------------

def mm3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.matmul(A, B)


def mv3(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.matmul(R, v.unsqueeze(-1)).squeeze(-1)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1, eps=1e-12)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q, dim=-1, eps=1e-12)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
            2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1.0 + m00 + m11 + m22, min=1e-10)) * 0.5
    qx = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-10)) * 0.5
    qy = torch.sqrt(torch.clamp(1.0 - m00 + m11 - m22, min=1e-10)) * 0.5
    qz = torch.sqrt(torch.clamp(1.0 - m00 - m11 + m22, min=1e-10)) * 0.5
    cands = torch.stack(
        (
            torch.stack((qw, (m21 - m12) / (4.0 * qw), (m02 - m20) / (4.0 * qw), (m10 - m01) / (4.0 * qw)), -1),
            torch.stack(((m21 - m12) / (4.0 * qx), qx, (m01 + m10) / (4.0 * qx), (m02 + m20) / (4.0 * qx)), -1),
            torch.stack(((m02 - m20) / (4.0 * qy), (m01 + m10) / (4.0 * qy), qy, (m12 + m21) / (4.0 * qy)), -1),
            torch.stack(((m10 - m01) / (4.0 * qz), (m02 + m20) / (4.0 * qz), (m12 + m21) / (4.0 * qz), qz), -1),
        ),
        dim=-2,
    )
    idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = torch.gather(cands, -2, idx[..., None, None].expand(idx.shape + (1, 4))).squeeze(-2)
    return quat_normalize(q)


def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), dim=-1).reshape(v.shape[:-1] + (3, 3))


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1.0 - c
    return torch.stack(
        (
            c + x * x * C, x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C, y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C,
        ),
        dim=-1,
    ).reshape(angle.shape + (3, 3))


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    theta2 = (v * v).sum(-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    K = skew(v)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(K.shape)
    return eye + a[..., None] * K + b[..., None] * mm3(K, K)


def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    v = q[..., 1:]
    sin_half = torch.linalg.norm(v, dim=-1, keepdim=True)
    half = torch.atan2(sin_half, q[..., :1])
    scale = torch.where(
        sin_half < 1e-6,
        2.0 / torch.clamp(q[..., :1], min=1e-6),
        2.0 * half / (sin_half + 1e-12),
    )
    return v * scale


def so3_log(R: torch.Tensor) -> torch.Tensor:
    return quat_to_rotvec(mat_to_quat(R))


def yaw_mat(R: torch.Tensor) -> torch.Tensor:
    """Heading (yaw-only) rotation matrix from R with smooth gimbal-lock fallback."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    nx2 = fx * fx + fy * fy
    w = torch.clamp((0.25 - nx2) / 0.20, 0.0, 1.0)
    sgn = torch.where(R[..., 2, 2] >= 0.0, 1.0, -1.0)
    ux = fx + w * sgn * R[..., 1, 1]
    uy = fy - w * sgn * R[..., 0, 1]
    n = torch.sqrt(ux * ux + uy * uy + 1e-6)
    c, s = ux / n, uy / n
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), dim=-1).reshape(R.shape[:-2] + (3, 3))


def yaw_angle_from_mat(R: torch.Tensor) -> torch.Tensor:
    H = yaw_mat(R)
    return torch.atan2(H[..., 1, 0], H[..., 0, 0])


def yaw_angle_from_quat(q: torch.Tensor) -> torch.Tensor:
    return yaw_angle_from_mat(quat_to_mat(q))


def rot_z(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    o, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, o, s, c, o, o, o, one), dim=-1).reshape(angle.shape + (3, 3))


def mat_to_6d(R: torch.Tensor) -> torch.Tensor:
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


def rot_geodesic_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    """Differentiable geodesic angle in [0, pi] between rotation matrices."""
    R_rel = mm3(Ra.transpose(-1, -2), Rb)
    q_rel = mat_to_quat(R_rel)
    sin_half = torch.linalg.norm(q_rel[..., 1:], dim=-1)
    return 2.0 * torch.atan2(sin_half, torch.clamp(q_rel[..., 0].abs(), min=1e-7))


def quat_geodesic_angle(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
    qa = F.normalize(qa, dim=-1, eps=1e-12)
    qb = F.normalize(qb, dim=-1, eps=1e-12)
    q_rel = quat_mul(quat_conj(qa), qb)
    sin_half = torch.linalg.norm(q_rel[..., 1:], dim=-1)
    return 2.0 * torch.atan2(sin_half, torch.clamp(q_rel[..., 0].abs(), min=1e-7))


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


# ---------------------------------------------------------------------------
# Canonical WAVState and differentiable delta / integration
# ---------------------------------------------------------------------------

@dataclass
class WAVState:
    """Canonical 31-slot state representation shared across WAV, FK, rewards, and bench.

    Shapes (leading batch dims ``*`` arbitrary):
        q:            (..., 31) canonical joint positions (rad, absent slots = 0)
        qd:           (..., 31) canonical joint velocities (rad/s, absent slots = 0)
        root_pos:     (..., 3)  world root position (m)
        root_quat:    (..., 4)  world root orientation quaternion (wxyz)
        root_lin_vel: (..., 3)  heading-frame root linear velocity (m/s)
        root_ang_vel: (..., 3)  body-frame root angular velocity (rad/s)
    """

    q: torch.Tensor
    qd: torch.Tensor
    root_pos: torch.Tensor
    root_quat: torch.Tensor
    root_lin_vel: torch.Tensor
    root_ang_vel: torch.Tensor

    def rot_mat(self) -> torch.Tensor:
        return quat_to_mat(self.root_quat)

    def heading_mat(self) -> torch.Tensor:
        return yaw_mat(self.rot_mat())

    def world_lin_vel(self) -> torch.Tensor:
        return mv3(self.heading_mat(), self.root_lin_vel)

    def world_ang_vel(self) -> torch.Tensor:
        return mv3(self.rot_mat(), self.root_ang_vel)

    def projected_gravity(self) -> torch.Tensor:
        """g_body = -R^T e_z (equals -3rd row of R)."""
        return -self.rot_mat()[..., 2, :]

    def proprio_obs(self) -> torch.Tensor:
        """68-D privilege-free proprioceptive obs: [q(31), qd(31), root_ang_vel_body(3), g_body(3)]."""
        return torch.cat((self.q, self.qd, self.root_ang_vel, self.projected_gravity()), dim=-1)

    def base_state_token(self, length_scale: float | torch.Tensor = 1.0) -> torch.Tensor:
        """4-D size-normalized base state token S_t = [z / r, v_heading / r]."""
        r = length_scale
        return torch.cat((self.root_pos[..., 2:3] / r, self.root_lin_vel / r), dim=-1)

    def pack_vector(self) -> torch.Tensor:
        """Pack into a flat (..., 75) tensor for replay buffers / serialization."""
        return torch.cat(
            (self.q, self.qd, self.root_pos, self.root_quat, self.root_lin_vel, self.root_ang_vel),
            dim=-1,
        )

    @staticmethod
    def unpack_vector(vec: torch.Tensor) -> WAVState:
        q, qd, p, quat, v_h, w_b = vec.split((NUM_SLOTS, NUM_SLOTS, 3, 4, 3, 3), dim=-1)
        return WAVState(q=q, qd=qd, root_pos=p, root_quat=quat, root_lin_vel=v_h, root_ang_vel=w_b)

    def clone(self) -> WAVState:
        return WAVState(
            q=self.q.clone(),
            qd=self.qd.clone(),
            root_pos=self.root_pos.clone(),
            root_quat=self.root_quat.clone(),
            root_lin_vel=self.root_lin_vel.clone(),
            root_ang_vel=self.root_ang_vel.clone(),
        )

    def detach(self) -> WAVState:
        return WAVState(
            q=self.q.detach(),
            qd=self.qd.detach(),
            root_pos=self.root_pos.detach(),
            root_quat=self.root_quat.detach(),
            root_lin_vel=self.root_lin_vel.detach(),
            root_ang_vel=self.root_ang_vel.detach(),
        )

    def to(self, device: torch.device | str) -> WAVState:
        return WAVState(
            q=self.q.to(device),
            qd=self.qd.to(device),
            root_pos=self.root_pos.to(device),
            root_quat=self.root_quat.to(device),
            root_lin_vel=self.root_lin_vel.to(device),
            root_ang_vel=self.root_ang_vel.to(device),
        )

    def __getitem__(self, idx) -> WAVState:
        return WAVState(
            q=self.q[idx],
            qd=self.qd[idx],
            root_pos=self.root_pos[idx],
            root_quat=self.root_quat[idx],
            root_lin_vel=self.root_lin_vel[idx],
            root_ang_vel=self.root_ang_vel[idx],
        )


def compute_state_delta(
    s_curr: WAVState,
    s_next: WAVState,
    slot_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 74-D state delta from s_curr to s_next.

    Layout (74-D):
        [dq(31), dqd(31), dv_heading(3), dw_body(3), dz(1), dxy_heading(2), drotvec_body(3)]
    """
    mask = slot_mask.to(device=s_curr.q.device, dtype=s_curr.q.dtype)
    dq = (s_next.q - s_curr.q) * mask
    dqd = (s_next.qd - s_curr.qd) * mask
    dv_h = s_next.root_lin_vel - s_curr.root_lin_vel
    dw_b = s_next.root_ang_vel - s_curr.root_ang_vel

    R0 = quat_to_mat(s_curr.root_quat)
    R1 = quat_to_mat(s_next.root_quat)
    H0 = yaw_mat(R0)

    dp_w = s_next.root_pos - s_curr.root_pos
    dp_h = mv3(H0.transpose(-1, -2), dp_w)
    dz = dp_w[..., 2:3]
    dxy_h = dp_h[..., :2]
    drotvec_b = so3_log(mm3(R0.transpose(-1, -2), R1))

    return torch.cat((dq, dqd, dv_h, dw_b, dz, dxy_h, drotvec_b), dim=-1)


def integrate_state(
    state: WAVState,
    delta: torch.Tensor,
    slot_mask: torch.Tensor,
    dt: float = CONTROL_DT,
) -> WAVState:
    """Differentiably integrate 74-D WM delta onto WAVState.

    Args:
        state: current WAVState
        delta: (..., 74) [dq(31), dqd(31), dv_heading(3), dw_body(3), dz(1), dxy_heading(2), drotvec_body(3)]
        slot_mask: (31,) or broadcastable binary mask {0, 1}
        dt: control timestep (kept for API consistency; delta is already per-step increment)
    """
    _ = dt
    mask = slot_mask.to(device=delta.device, dtype=delta.dtype)
    dq, dqd, dv_h, dw_b, dz, dxy_h, drotvec_b = delta.split((NUM_SLOTS, NUM_SLOTS, 3, 3, 1, 2, 3), dim=-1)

    q1 = (state.q + dq) * mask
    qd1 = (state.qd + dqd) * mask
    v1 = state.root_lin_vel + dv_h
    w1 = state.root_ang_vel + dw_b

    R0 = quat_to_mat(state.root_quat)
    H0 = yaw_mat(R0)
    dp_h = torch.cat((dxy_h, dz), dim=-1)
    p1 = state.root_pos + mv3(H0, dp_h)
    R1 = mm3(R0, so3_exp(drotvec_b))
    quat1 = mat_to_quat(R1)

    return WAVState(
        q=q1,
        qd=qd1,
        root_pos=p1,
        root_quat=quat1,
        root_lin_vel=v1,
        root_ang_vel=w1,
    )


def world_tuple_to_wav_state(
    root_pos: torch.Tensor,
    root_rot_or_quat: torch.Tensor,
    root_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    q_native: torch.Tensor,
    qd_native: torch.Tensor,
    native_to_slot: Sequence[int] | torch.Tensor,
) -> WAVState:
    """Convert simulator world state (e.g. PartyMimic TrackingSim.state()) to canonical WAVState."""
    if root_rot_or_quat.shape[-1] == 3 and root_rot_or_quat.shape[-2] == 3:
        R = root_rot_or_quat
        quat = mat_to_quat(R)
    else:
        quat = quat_normalize(root_rot_or_quat)
        R = quat_to_mat(quat)
    H = yaw_mat(R)
    v_h = mv3(H.transpose(-1, -2), root_lin_vel_w)
    w_b = mv3(R.transpose(-1, -2), root_ang_vel_w)
    q_slot = native_to_canonical(q_native, native_to_slot)
    qd_slot = native_to_canonical(qd_native, native_to_slot)
    return WAVState(
        q=q_slot,
        qd=qd_slot,
        root_pos=root_pos,
        root_quat=quat,
        root_lin_vel=v_h,
        root_ang_vel=w_b,
    )


# ---------------------------------------------------------------------------
# Differentiable native <-> 31-slot joint & action mapping
# ---------------------------------------------------------------------------

def native_to_canonical(x_native: torch.Tensor, native_to_slot: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Differentiably scatter native joint vector (..., J) -> canonical (..., 31)."""
    idx = (
        native_to_slot
        if isinstance(native_to_slot, torch.Tensor)
        else torch.tensor(native_to_slot, dtype=torch.long, device=x_native.device)
    ).to(x_native.device)
    out = x_native.new_zeros(x_native.shape[:-1] + (NUM_SLOTS,))
    return out.scatter(-1, idx.expand(x_native.shape), x_native)


def canonical_to_native(x_slot: torch.Tensor, native_to_slot: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Differentiably gather canonical (..., 31) -> native joint vector (..., J)."""
    idx = (
        native_to_slot
        if isinstance(native_to_slot, torch.Tensor)
        else torch.tensor(native_to_slot, dtype=torch.long, device=x_slot.device)
    ).to(x_slot.device)
    return torch.index_select(x_slot, -1, idx)


def native_action_to_canonical(
    a_native: torch.Tensor,
    action_scale_native: torch.Tensor,
    native_to_slot: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Convert raw policy action a_native -> canonical 31-slot radian offset (q_target - default_q)."""
    return native_to_canonical(a_native * action_scale_native.to(a_native.device, a_native.dtype), native_to_slot)


def canonical_action_to_native(
    a_slot: torch.Tensor,
    action_scale_native: torch.Tensor,
    native_to_slot: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Convert canonical 31-slot radian offset -> raw native policy action a_native."""
    a_rad = canonical_to_native(a_slot, native_to_slot)
    return a_rad / action_scale_native.to(a_slot.device, a_slot.dtype).clamp(min=1e-8)


# ---------------------------------------------------------------------------
# History & reference window helpers
# ---------------------------------------------------------------------------

def build_history_tokens(
    obs_hist_50: torch.Tensor,
    act_hist_50: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice 50-step buffers (..., 50, 68) & (..., 50, 31) into H_old (8) and H_recent (10).

    Returns:
        h_old: (..., 8, 99)
        h_recent: (..., 10, 99)
        old_offsets: (8,) long tensor [-49, -44, -39, -34, -29, -24, -19, -14]
        recent_offsets: (10,) long tensor [-9, -8, ..., 0]
    """
    assert obs_hist_50.shape[-2] == 50 and obs_hist_50.shape[-1] == OBS_DIM, obs_hist_50.shape
    assert act_hist_50.shape[-2] == 50 and act_hist_50.shape[-1] == NUM_SLOTS, act_hist_50.shape
    dev = obs_hist_50.device
    full = torch.cat((obs_hist_50, act_hist_50), dim=-1)  # (..., 50, 99)
    old_idx = torch.tensor(HISTORY_OLD_INDICES, dtype=torch.long, device=dev)
    rec_idx = torch.tensor(HISTORY_RECENT_INDICES, dtype=torch.long, device=dev)
    h_old = torch.index_select(full, -2, old_idx)
    h_recent = torch.index_select(full, -2, rec_idx)
    old_off = torch.tensor(HISTORY_OLD_OFFSETS, dtype=torch.long, device=dev)
    rec_off = torch.tensor(HISTORY_RECENT_OFFSETS, dtype=torch.long, device=dev)
    return h_old, h_recent, old_off, rec_off


def sample_ref_offsets(
    batch_size: int,
    device: torch.device | str,
    deterministic: bool = False,
    deterministic_far: int = 15,
) -> torch.Tensor:
    """Return (batch_size, 6) integer frame offsets {0, 1, 2, 3, 4, u} with u ~ U{5..33}."""
    fixed = torch.tensor(REF_FIXED_OFFSETS, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
    if deterministic:
        far = torch.full((batch_size, 1), deterministic_far, dtype=torch.long, device=device)
    else:
        far = torch.randint(REF_RANDOM_MIN, REF_RANDOM_MAX + 1, (batch_size, 1), device=device)
    return torch.cat((fixed, far), dim=-1)
