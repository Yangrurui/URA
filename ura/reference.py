"""Reference-only inputs shared by pretraining, adaptation and evaluation."""

from dataclasses import dataclass

import torch

from .interfaces import NUM_SLOTS, mat_to_6d, mm3, mv3, quat_to_mat, sample_ref_offsets, yaw_mat


def initial_frames(start, end, offsets):
    """Clip relative offsets before addition. Reserve two transitions when available."""
    if offsets is None:
        return start.clone()
    latest = (end - start - 2).clamp_min(0)
    return start + torch.minimum(offsets.to(start.device).clamp_min(0), latest)


def build_ref_window(
    ref_body_pos_w: torch.Tensor,
    ref_body_rot_w: torch.Tensor,
    ref_q_slot: torch.Tensor,
    offsets: torch.Tensor,
    robot_root_pos: torch.Tensor,
    robot_root_quat: torch.Tensor,
    length_scale: float | torch.Tensor,
    slot_mask: torch.Tensor,
    reference_forcing: str = "none",
) -> torch.Tensor:
    """Build the 6-frame (B, 6, 158) WAV reference window in the robot's heading frame."""
    B, K, Nb, _ = ref_body_pos_w.shape
    R_root = quat_to_mat(robot_root_quat)
    H = yaw_mat(R_root)
    Ht = H.transpose(-1, -2)[:, None, None, :, :]

    if not torch.is_tensor(length_scale):
        r = float(length_scale)
    else:
        r = length_scale.view(B, 1, 1, 1)

    if reference_forcing == "xy":
        anchor = torch.cat((ref_body_pos_w[:, :1, :1, :2], torch.zeros_like(ref_body_pos_w[:, :1, :1, 2:3])), dim=-1)
        rel_p_w = ref_body_pos_w - anchor
        rel_p_w = rel_p_w - torch.cat(
            (torch.zeros_like(robot_root_pos[:, None, None, :2]), robot_root_pos[:, None, None, 2:3]),
            dim=-1,
        )
    elif reference_forcing == "xyz":
        rel_p_w = ref_body_pos_w - ref_body_pos_w[:, :1, :1, :]
    else:
        rel_p_w = ref_body_pos_w - robot_root_pos[:, None, None, :]

    p_h = mv3(Ht, rel_p_w) / r
    R_h = mm3(Ht, ref_body_rot_w)
    r6d = mat_to_6d(R_h)

    q_masked = ref_q_slot * slot_mask.to(ref_q_slot.device, ref_q_slot.dtype).view(1, 1, -1)
    dt_feat = (offsets.to(ref_q_slot.dtype) / 33.0).unsqueeze(-1)

    return torch.cat(
        (
            p_h.reshape(B, K, Nb * 3),
            r6d.reshape(B, K, Nb * 6),
            q_masked,
            dt_feat,
        ),
        dim=-1,
    )


def future_indices(frame, offsets, end):
    """Inclusive clip ends, even for concatenated motions and single-frame tails."""
    return torch.minimum(frame[..., None] + offsets, end[..., None])


@dataclass(frozen=True)
class Reference:
    root_pos: torch.Tensor
    positions: torch.Tensor
    rotations: torch.Tensor
    quaternions: torch.Tensor
    velocities: torch.Tensor
    spins: torch.Tensor
    joints: torch.Tensor
    ends: torch.Tensor

    def anchor(self, frame, state):
        """One horizontal translation shared by rewards, policy and terminal value."""
        delta = (state.root_pos[:, :2] - self.root_pos[frame, :2]).detach()
        return torch.nn.functional.pad(delta, (0, 1))[:, None, :]

    def window(self, frame, end, state, morph, shift=None, forcing="none", deterministic=False):
        offsets = sample_ref_offsets(len(frame), frame.device, deterministic=deterministic)
        future = future_indices(frame, offsets, end)
        positions = self.positions[future]
        if shift is not None:
            positions = positions + shift[:, None]
        return build_ref_window(
            positions,
            self.rotations[future],
            self.joints[future],
            offsets,
            state.root_pos,
            state.root_quat,
            morph.length_scale,
            morph.slot_mask,
            forcing,
        )

    def targets(self, frame, shift=None):
        positions = self.positions[frame]
        if shift is not None:
            positions = positions + shift
        return positions, self.quaternions[frame], self.velocities[frame], self.spins[frame]


class ActorHistory:
    """Rolling 10-step policy history. A reset fills only the corresponding lanes."""

    def __init__(self, obs):
        self.obs = obs[:, None].expand(-1, 10, -1)
        self.actions = obs.new_zeros((len(obs), 10, NUM_SLOTS))

    def update(self, obs, action, reset_ids=None):
        self.obs = torch.cat((self.obs[:, 1:], obs[:, None]), 1)
        self.actions = torch.cat((self.actions[:, 1:], action[:, None]), 1)
        if reset_ids is not None and len(reset_ids):
            self.obs[reset_ids] = obs[reset_ids, None]
            self.actions[reset_ids] = 0

    def predict(self, wav, ref, frame, clip, state, morph, bf16, deterministic=True):
        window = ref.window(frame, ref.ends[clip], state, morph, deterministic=deterministic)
        recent = torch.cat((self.obs, self.actions), -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            return wav.forward_actor(morph.kappa.expand(len(frame), -1), recent, window).float()
