"""Differentiable bridge for adapting external off-the-shelf trackers inside URA's WAV engine.

Specifically wraps PartyMimic's 250k Adam V2 encoder-decoder tracker (ckpt_250000.pt, read-only):
- Loads Policy weights strictly read-only without mutating /root/PartyMimic
- Freezes obs_norm, goal_norm, and motion encoder (enc); exposes ONLY decoder (dec) as trainable
- Retains a frozen initial snapshot (pi_init) for TD3+BC behavior-cloning anchoring
- Differentiably reconstructs PartyMimic's 87-D proprioceptive observation from WAVState + ref_root_R
  at every imagination step t=0..31 (zero privileged inputs!)
- Differentiably maps 25-DoF native PartyMimic actions -> canonical 31-slot radian offsets
  (explicitly aligning Adam V2 waist Roll/Pitch/Yaw -> canonical slots 13, 14, 12)
"""

from __future__ import annotations

import copy
import sys
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ura.interfaces import (
    NUM_SLOTS,
    WAVState,
    canonical_action_to_native,
    canonical_to_native,
    mat_to_6d,
    mm3,
    mv3,
    native_action_to_canonical,
    quat_to_mat,
    yaw_mat,
)
from ura.morphology import RobotMorphology, build_morphology

PARTYMIMIC_SRC = "/root/PartyMimic/src"
DEFAULT_ADAM_V2_CKPT = (
    "/root/PartyMimic/logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt"
)


def _ensure_partymimic_importable() -> None:
    if PARTYMIMIC_SRC not in sys.path:
        sys.path.insert(0, PARTYMIMIC_SRC)


def compute_pm_goal_from_ref(
    ref_root_p_curr: torch.Tensor,
    ref_root_R_curr: torch.Tensor,
    ref_root_p_next: torch.Tensor,
    ref_root_R_next: torch.Tensor,
    ref_root_v_next_w: torch.Tensor,
    ref_root_w_next_w: torch.Tensor,
    ref_q_next_native: torch.Tensor,
    ref_qd_next_native: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct exact 65-D PartyMimic K=1 goal vector from reference frames (f, f+1).

    Matches partymimic.motion.MotionLib.goal(f, K=1) bit-for-bit.
    """
    H = yaw_mat(ref_root_R_curr)
    Ht = H.transpose(-1, -2)
    dp = mv3(Ht, ref_root_p_next - ref_root_p_curr)
    rot = mat_to_6d(mm3(Ht, ref_root_R_next))
    R_next_t = ref_root_R_next.transpose(-1, -2)
    v_local = mv3(R_next_t, ref_root_v_next_w)
    w_local = mv3(R_next_t, ref_root_w_next_w)
    return torch.cat(
        (dp, rot, v_local, w_local, ref_q_next_native, ref_qd_next_native * 0.1),
        dim=-1,
    )


class PartyMimicExternalBridge(nn.Module):
    """Differentiable adapter wrapping PartyMimic's pretrained Adam V2 encoder-decoder Policy."""

    def __init__(
        self,
        ckpt_path: str = DEFAULT_ADAM_V2_CKPT,
        morph: Optional[RobotMorphology] = None,
        device: torch.device | str = "cuda",
        use_ema_weights: bool = True,
    ):
        super().__init__()
        _ensure_partymimic_importable()
        from partymimic.adam_v2.adam_v2_constants import SPEC as adam_spec
        from partymimic.mdp import obs_dim as pm_obs_dim
        from partymimic.networks import Policy, policy_kwargs

        self.ckpt_path = ckpt_path
        self.device_str = str(device)
        self.morph = morph if morph is not None else build_morphology("adam_v2", device=device)

        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        a_ = ck["args"]
        self.hist_len: int = int(a_.get("hist", 10))
        self.goal_frames: int = int(a_.get("goal_frames", 1))
        self.num_native_joints: int = int(adam_spec.num_joints)  # 25
        self.obs_dim: int = int(
            pm_obs_dim(
                self.num_native_joints,
                a_.get("interface", "joint"),
                a_.get("obs_err", "none"),
            )
        )  # 87
        self.goal_dim: int = int(self.goal_frames * (15 + 2 * self.num_native_joints))  # 65

        enc_h = [int(x) for x in a_["enc_hidden"].split(",")]
        dec_h = [int(x) for x in a_["dec_hidden"].split(",")]
        pi = Policy(
            self.obs_dim,
            self.goal_dim,
            self.num_native_joints,
            hist=self.hist_len,
            enc_hidden=enc_h,
            dec_hidden=dec_h,
            **policy_kwargs(a_, adam_spec),
        ).to(device)

        state_key = "pi" if (use_ema_weights or "pi_live" not in ck) else "pi_live"
        pi.load_state_dict(ck[state_key])
        self.pi = pi

        # Frozen reference copy for TD3+BC behavior-cloning anchor
        self.pi_init = copy.deepcopy(pi).to(device)
        self.pi_init.eval()
        for p in self.pi_init.parameters():
            p.requires_grad_(False)

        # Register differentiable mapping buffers (native 25-DoF <-> canonical 31-slot)
        self.register_buffer(
            "native_to_slot",
            torch.tensor(self.morph.native_to_slot, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "default_q_native", self.morph.default_q_native.to(device=device, dtype=torch.float32)
        )
        self.register_buffer(
            "action_scale_native",
            self.morph.action_scale_native.to(device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "slot_mask", self.morph.slot_mask.to(device=device, dtype=torch.float32)
        )

        # Enforce URA freezing invariant: freeze enc + obs_norm + goal_norm; train dec ONLY
        self.configure_trainable(train_decoder_only=True)

    def configure_trainable(self, train_decoder_only: bool = True) -> None:
        """Freeze encoder and running normalizers; enable gradients only on decoder."""
        self.pi.eval()
        for p in self.pi.parameters():
            p.requires_grad_(False)
        if train_decoder_only:
            for p in self.pi.dec.parameters():
                p.requires_grad_(True)
        else:
            for p in self.pi.parameters():
                p.requires_grad_(True)

    def trainable_parameters(self):
        return [p for p in self.pi.parameters() if p.requires_grad]

    def reset_to_initial_weights(self) -> None:
        """Restore live policy weights back to initial pretrained checkpoint."""
        with torch.no_grad():
            self.pi.load_state_dict(self.pi_init.state_dict())
        self.configure_trainable(train_decoder_only=True)

    def reconstruct_pm_obs(
        self,
        state: WAVState,
        a_prev_slot: torch.Tensor,
        ref_root_R: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiably reconstruct PartyMimic's 87-D privilege-free observation from WAVState.

        Exact layout matching partymimic.mdp.MDP.obs (with zero privileged offsets):
            [q_native - default_q_native (25), qd_native (25), root_ang_vel_body (3),
             g_body (3), a_prev_native (25), rel_rot6d = mat_to_6d(R^T @ ref_root_R) (6)]
        """
        q_native = canonical_to_native(state.q, self.native_to_slot)
        qd_native = canonical_to_native(state.qd, self.native_to_slot)
        ang_b = state.root_ang_vel
        R = quat_to_mat(state.root_quat)
        g_b = -R[..., 2, :]
        a_prev_native = canonical_action_to_native(
            a_prev_slot, self.action_scale_native, self.native_to_slot
        )
        rel_rot6d = mat_to_6d(mm3(R.transpose(-1, -2), ref_root_R))
        return torch.cat(
            (q_native - self.default_q_native, qd_native, ang_b, g_b, a_prev_native, rel_rot6d),
            dim=-1,
        )

    def native_to_canonical_action(self, a_native: torch.Tensor) -> torch.Tensor:
        """Differentiably map 25-DoF native PartyMimic action -> 31-slot radian offset."""
        a_slot = native_action_to_canonical(a_native, self.action_scale_native, self.native_to_slot)
        return a_slot * self.slot_mask

    def canonical_to_native_action(self, a_slot: torch.Tensor) -> torch.Tensor:
        """Differentiably map 31-slot radian offset -> 25-DoF native PartyMimic action."""
        return canonical_action_to_native(a_slot, self.action_scale_native, self.native_to_slot)

    def forward_native(
        self,
        pm_obs_hist: torch.Tensor,
        pm_goal: torch.Tensor,
        use_init_policy: bool = False,
        *,
        latent: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run PartyMimic Policy on (B, 10, 87) obs history and (B, 65) goal -> (B, 25) native action."""
        pol = self.pi_init if use_init_policy else self.pi
        if use_init_policy:
            with torch.no_grad():
                return pol(pm_obs_hist, pm_goal, z=latent)
        with torch.no_grad():
            z = pol.encode(pm_goal) if latent is None else latent
        return pol(pm_obs_hist, pm_goal, z=z)

    def forward_canonical(
        self,
        pm_obs_hist: torch.Tensor,
        pm_goal: torch.Tensor,
        use_init_policy: bool = False,
        *,
        latent: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (a_canon (B, 31), a_native (B, 25)) with full differentiability through dec."""
        a_native = self.forward_native(pm_obs_hist, pm_goal, use_init_policy=use_init_policy, latent=latent)
        a_canon = self.native_to_canonical_action(a_native)
        return a_canon, a_native

    def bc_anchor_loss(
        self,
        pm_obs_hist: torch.Tensor,
        pm_goal: torch.Tensor,
        a_canon_live: Optional[torch.Tensor] = None,
        *,
        latent: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """TD3+BC behavior-cloning anchor toward initial frozen policy pi_init (in canonical rad^2)."""
        if a_canon_live is None:
            a_canon_live, _ = self.forward_canonical(pm_obs_hist, pm_goal, latent=latent)
        with torch.no_grad():
            a_canon_init, _ = self.forward_canonical(pm_obs_hist, pm_goal, use_init_policy=True, latent=latent)
        diff = (a_canon_live - a_canon_init) * self.slot_mask
        active_cnt = self.slot_mask.sum().clamp(min=1.0)
        return (diff * diff).sum(dim=-1).mean() / active_cnt

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.pi.parameters())
        trainable = sum(p.numel() for p in self.pi.parameters() if p.requires_grad)
        enc = sum(p.numel() for p in self.pi.enc.parameters())
        dec = sum(p.numel() for p in self.pi.dec.parameters())
        return {
            "total": total,
            "trainable": trainable,
            "enc_frozen": enc,
            "dec_trainable": dec,
        }
