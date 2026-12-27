"""Differentiable analytic tracking rewards, termination probabilities, and TD(lambda) targets.

Implements URA (arXiv:2612.29055, SPEC.md Section 3.4):
- Body height (w=0.5, sigma=0.3*r)
- Body position (w=1.0, sigma=0.3*r)
- Body rotation (w=1.0, sigma=0.4 rad)
- Linear velocity (w=1.0, sigma=1.0*r)
- Angular velocity (w=1.0, sigma=3.14 rad/s)
- Survival bonus (+1.0)
- Action-rate penalty (-0.1)
- Joint-limit penalty (-10.0)
- Differentiable termination probability d_t at max body deviation > 0.5*r
- Differentiable imagined return J (Eq. 3) with gamma=0.99 & TD(lambda=0.95) critic targets
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class RewardConfig:
    w_height: float = 0.5
    sigma_height: float = 0.3
    w_pos: float = 1.0
    sigma_pos: float = 0.3
    w_rot: float = 1.0
    sigma_rot: float = 0.4
    w_linvel: float = 1.0
    sigma_linvel: float = 1.0
    w_angvel: float = 1.0
    sigma_angvel: float = 3.14
    w_survival: float = 1.0
    w_action_rate: float = -0.1
    w_joint_limit: float = -10.0
    term_dist: float = 0.5       # 0.5 * r (0.5 m at G1 scale)
    term_temp: float = 0.03      # smooth sigmoid temperature * r for differentiable d_t
    gamma: float = 0.99
    td_lambda: float = 0.95
    dt: float = 0.02
    scale_by_dt: bool = False    # paper writes raw per-step weights (survival=1.0); keep toggleable


def quat_geodesic_sq(q_a: torch.Tensor, q_b: torch.Tensor) -> torch.Tensor:
    """Differentiable squared geodesic rotation angle (rad^2) between wxyz quaternions.

    Uses smooth clamp on |<q_a, q_b>| so backward is finite even at exact alignment.
    """
    q_a = F.normalize(q_a, dim=-1)
    q_b = F.normalize(q_b, dim=-1)
    dot = (q_a * q_b).sum(dim=-1).abs().clamp(max=1.0 - 1e-6)
    # 2 * acos(dot) is the geodesic angle in [0, pi]
    angle = 2.0 * torch.acos(dot)
    return angle * angle


def compute_tracking_reward_and_done(
    body_pos: torch.Tensor,
    body_quat: torch.Tensor,
    body_linvel: torch.Tensor,
    body_angvel: torch.Tensor,
    ref_body_pos: torch.Tensor,
    ref_body_quat: torch.Tensor,
    ref_body_linvel: torch.Tensor,
    ref_body_angvel: torch.Tensor,
    q: torch.Tensor,
    q_min: torch.Tensor,
    q_max: torch.Tensor,
    action: torch.Tensor,
    action_prev: torch.Tensor,
    slot_mask: torch.Tensor,
    length_scale: torch.Tensor | float = 1.0,
    cfg: Optional[RewardConfig] = None,
    reference_forcing: str = "none",
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute differentiable analytic tracking reward r_t and termination prob d_t.

    Args:
        body_pos, ref_body_pos: (B, N_b, 3) world-frame tracked body positions (index 0 = root/pelvis)
        body_quat, ref_body_quat: (B, N_b, 4) wxyz quaternions
        body_linvel, ref_body_linvel: (B, N_b, 3) linear velocities
        body_angvel, ref_body_angvel: (B, N_b, 3) angular velocities
        q, q_min, q_max, action, action_prev, slot_mask: (B, 31) or broadcastable (1, 31)
        length_scale: scalar or (B,) robot length scale r (r=1.0 at G1 scale)
        reference_forcing: "none" | "xy" | "xyz" (re-anchors ref positions to robot root when no global loc)
    Returns:
        r_t: (B,) differentiable per-step reward
        d_t: (B,) differentiable termination probability in (0, 1)
        terms: dict of scalar/per-env diagnostic components
    """
    c = cfg if cfg is not None else RewardConfig()
    if not torch.is_tensor(length_scale):
        r = torch.full((body_pos.shape[0],), float(length_scale), device=body_pos.device, dtype=body_pos.dtype)
    else:
        r = length_scale.to(device=body_pos.device, dtype=body_pos.dtype).reshape(-1)
        if r.shape[0] == 1 and body_pos.shape[0] > 1:
            r = r.expand(body_pos.shape[0])

    # Optional Reference Forcing (SPEC.md Section 6.1): re-anchor reference to current root xy or xyz
    if reference_forcing == "xy":
        shift = torch.zeros_like(body_pos[:, :1, :])
        shift[..., :2] = body_pos[:, :1, :2] - ref_body_pos[:, :1, :2]
        ref_pos_eff = ref_body_pos + shift
    elif reference_forcing == "xyz":
        shift = body_pos[:, :1, :] - ref_body_pos[:, :1, :]
        ref_pos_eff = ref_body_pos + shift
    elif reference_forcing == "none":
        ref_pos_eff = ref_body_pos
    else:
        raise ValueError(f"Unknown reference_forcing={reference_forcing!r}; expected none|xy|xyz")

    # 1. Body height error (mean squared z error across tracked bodies)
    e_h_sq = ((body_pos[..., 2] - ref_pos_eff[..., 2]) ** 2).mean(dim=-1)
    r_height = c.w_height * torch.exp(-e_h_sq / ((c.sigma_height * r) ** 2).clamp(min=1e-6))

    # 2. Body 3D position error
    body_dist_sq = ((body_pos - ref_pos_eff) ** 2).sum(dim=-1)  # (B, N_b)
    e_pos_sq = body_dist_sq.mean(dim=-1)
    r_pos = c.w_pos * torch.exp(-e_pos_sq / ((c.sigma_pos * r) ** 2).clamp(min=1e-6))

    # 3. Body rotation error
    e_rot_sq = quat_geodesic_sq(body_quat, ref_body_quat).mean(dim=-1)
    r_rot = c.w_rot * torch.exp(-e_rot_sq / (c.sigma_rot ** 2))

    # 4. Linear velocity error
    e_lv_sq = ((body_linvel - ref_body_linvel) ** 2).sum(dim=-1).mean(dim=-1)
    r_linvel = c.w_linvel * torch.exp(-e_lv_sq / ((c.sigma_linvel * r) ** 2).clamp(min=1e-6))

    # 5. Angular velocity error
    e_av_sq = ((body_angvel - ref_body_angvel) ** 2).sum(dim=-1).mean(dim=-1)
    r_angvel = c.w_angvel * torch.exp(-e_av_sq / (c.sigma_angvel ** 2))

    # 6. Survival bonus
    r_surv = torch.full_like(r_pos, c.w_survival)

    # 7. Action-rate penalty (sum over active slots)
    da = (action - action_prev) * slot_mask
    r_act_rate = c.w_action_rate * (da * da).sum(dim=-1)

    # 8. Joint-limit penalty (sum over active slots violating [q_min, q_max])
    viol = (F.relu(q - q_max) + F.relu(q_min - q)) * slot_mask
    r_jlim = c.w_joint_limit * viol.sum(dim=-1)

    r_total = r_height + r_pos + r_rot + r_linvel + r_angvel + r_surv + r_act_rate + r_jlim
    if c.scale_by_dt:
        r_total = r_total * c.dt

    # Differentiable termination probability: max body deviation > 0.5 * r
    body_dist = torch.sqrt(body_dist_sq + 1e-8)  # (B, N_b)
    max_dev = body_dist.max(dim=-1).values  # (B,)
    d_t = torch.sigmoid((max_dev - c.term_dist * r) / (c.term_temp * r).clamp(min=1e-6))

    terms = {
        "r_height": r_height,
        "r_pos": r_pos,
        "r_rot": r_rot,
        "r_linvel": r_linvel,
        "r_angvel": r_angvel,
        "r_surv": r_surv,
        "r_act_rate": r_act_rate,
        "r_jlim": r_jlim,
        "max_body_dev": max_dev,
    }
    return r_total, d_t, terms


def compute_imagined_return(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    v_bootstrap: Optional[torch.Tensor],
    gamma: float = 0.99,
    clip_end_mask: Optional[torch.Tensor] = None,
    v_steps: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable imagined return J (Eq. 3, SPEC.md Section 3.4).

    J = sum_{t=0}^{T-1} gamma^t * c_t * r_t + gamma^T * c_T * V(s_hat_T)
    where c_0 = 1 and c_t = prod_{i < t} (1 - d_i).

    If ``clip_end_mask`` (T, B) is provided (1.0 on the step where the reference clip ends),
    the rollout truncates at that step and bootstraps with ``v_steps[t]`` (value of s_{t+1}).

    Args:
        rewards: (T, B)
        dones: (T, B) termination probabilities in [0, 1]
        v_bootstrap: (B,) value estimate V(s_hat_T), or None if no value bootstrap (e.g. no_value ablation)
        gamma: discount factor (0.99)
        clip_end_mask: optional (T, B) boolean/float mask for reference clip truncation
        v_steps: optional (T, B) values V(s_hat_{t+1}) used only when clip_end_mask triggers
    Returns:
        J: (B,) differentiable scalar return per trajectory
        c_t: (T, B) cumulative survival probabilities
        c_T: (B,) final cumulative survival probability
    """
    T, B = rewards.shape
    device, dtype = rewards.device, rewards.dtype

    # Use explicit loop for cumprod stability & zero-gradient safety
    c_list = []
    c_curr = torch.ones(B, device=device, dtype=dtype)
    trunc_boot = torch.zeros(B, device=device, dtype=dtype)
    active = torch.ones(B, device=device, dtype=dtype)

    for t in range(T):
        c_list.append(c_curr * active)
        surv_next = c_curr * (1.0 - dones[t])
        if clip_end_mask is not None:
            ended = clip_end_mask[t].to(dtype) * active
            if v_steps is not None:
                trunc_boot = trunc_boot + ended * (gamma ** (t + 1)) * surv_next * v_steps[t]
            active = active * (1.0 - clip_end_mask[t].to(dtype))
        c_curr = surv_next

    c_t = torch.stack(c_list, dim=0)  # (T, B)
    c_T = c_curr * active
    discounts = (gamma ** torch.arange(T, device=device, dtype=dtype)).unsqueeze(-1)  # (T, 1)

    J = (discounts * c_t * rewards).sum(dim=0) + trunc_boot
    if v_bootstrap is not None:
        J = J + (gamma ** T) * c_T * v_bootstrap
    return J, c_t, c_T


@torch.no_grad()
def compute_td_lambda_targets(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    v_last: torch.Tensor,
    gamma: float = 0.99,
    td_lambda: float = 0.95,
) -> torch.Tensor:
    """Compute stop-gradient TD(lambda) return targets for critic fitting (SPEC.md Section 3.4).

    Args:
        rewards: (T, B)
        dones: (T, B) termination probabilities in [0, 1]
        values: (T, B) V(s_0..s_{T-1})
        v_last: (B,) V(s_T)
    Returns:
        targets: (T, B) TD(lambda) targets for V(s_0..s_{T-1})
    """
    T, B = rewards.shape
    targets = torch.zeros_like(rewards)
    next_ret = v_last.detach()
    for t in range(T - 1, -1, -1):
        cont = 1.0 - dones[t].detach()
        v_next = v_last.detach() if t == T - 1 else values[t + 1].detach()
        # G_t^lambda = r_t + gamma * (1 - d_t) * ((1 - lambda) * V(s_{t+1}) + lambda * G_{t+1}^lambda)
        next_ret = rewards[t].detach() + gamma * cont * ((1.0 - td_lambda) * v_next + td_lambda * next_ret)
        targets[t] = next_ret
    return targets
