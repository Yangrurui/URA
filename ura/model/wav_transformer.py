"""Privilege-free World-Action-Value (WAV) Mixture-of-Transformers (MoT) architecture.

Implements URA (arXiv:2612.29055, SPEC.md Section 3):
- Canonical 31-slot joint interface & 722-D dimensionless physical descriptor kappa_r
- Hierarchical morphology encoder: per-slot MLP+RMSNorm -> e_j, pooled -> M (4) & M_act (4)
- 4-layer MoT Transformer (D=256, 4 heads, SwiGLU d_ff=1024, Pre-RMSNorm, 3 role weights:
  context / world_model / action) with true temporal-offset RoPE on H_old & H_recent
- Strict 7x7 block attention mask isolating Policy (R, Q_a) from (H_old, S, Q_s)
- Two-pass execution with KV reuse: forward_actor (deployment graph) & forward_wm_step
- Slot-conditioned hypernetwork action readout (Eq. 1)
- Privilege-free Value MLP (~0.9M params) reading pooled H_old + state + ref + morph
- Pretraining-only Auxiliary SysID decoder (discarded/skipped during deployment & adaptation)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ura.model import _bf16, _heads


# Exact 7x7 block attention mask from URA Fig. 1 / SPEC.md Section 3.2
# Group order: [0: M, 1: H_old, 2: H_recent, 3: S, 4: R, 5: Q_a, 6: Q_s]
# Entry (row, col) == 1 means query group `row` attends to key/value group `col`.
BLOCK_MASK_7X7: Tuple[Tuple[int, ...], ...] = (
    (1, 0, 0, 0, 0, 0, 0),  # 0: M        (ctx)
    (1, 1, 1, 0, 0, 0, 0),  # 1: H_old    (ctx)
    (1, 0, 1, 0, 0, 0, 0),  # 2: H_recent (ctx)
    (1, 1, 1, 1, 0, 0, 0),  # 3: S        (wm)
    (0, 0, 1, 0, 1, 0, 0),  # 4: R        (act)
    (0, 0, 1, 0, 1, 1, 0),  # 5: Q_a      (act)
    (1, 1, 1, 1, 0, 0, 1),  # 6: Q_s      (wm)
)

from ura.interfaces import (
    HISTORY_OLD_INDICES as H_OLD_INDICES,  # noqa: F401 - historical public alias
    HISTORY_OLD_OFFSETS as H_OLD_OFFSETS,
    HISTORY_RECENT_INDICES as H_RECENT_INDICES,  # noqa: F401 - historical public alias
    HISTORY_RECENT_OFFSETS as H_RECENT_OFFSETS,
)


def extract_history_slices(hist_50: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Slice a 50-step proprioceptive+action history (..., 50, D_in) into (H_old, H_recent).

    Args:
        hist_50: Tensor of shape (..., 50, D_in), oldest at index 0 and newest (step t) at index 49.
    Returns:
        h_old: (..., 8, D_in) every 5th frame of the earlier 40 steps
        h_recent: (..., 10, D_in) the 10 most recent steps
    """
    if hist_50.shape[-2] != 50:
        raise ValueError(f"Expected 50-step history, got shape {tuple(hist_50.shape)}")
    return hist_50[..., :40:5, :], hist_50[..., 40:, :]


@dataclass
class WAVConfig:
    num_slots: int = 31
    slot_feat_dim: int = 23
    glob_feat_dim: int = 9
    obs_dim: int = 68          # q(31) + qd(31) + ang_vel_body(3) + g_body(3)
    action_dim: int = 31       # canonical 31-slot PD offset
    base_state_dim: int = 4    # [z/r, v_heading(3)/r]
    ref_num_frames: int = 6    # {0,1,2,3,4} U {u ~ U(5..33)}
    ref_frame_dim: int = 158   # 14*3 pos + 14*6 rot6d + 31 q_ref + 1 dt_norm
    delta_dim: int = 74        # dq(31) + dqd(31) + dv_h(3) + dw_b(3) + dz(1) + dxy_h(2) + drotvec_b(3)
    xi_dim: int = 8            # auxiliary pretraining-only SysID target dim
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 1024
    num_morph_tokens: int = 4
    n_old_tokens: int = 8
    n_recent_tokens: int = 10
    value_hidden: int = 512
    rope_theta: float = 10000.0
    eps: float = 1e-6

    @property
    def kappa_dim(self) -> int:
        return self.num_slots * self.slot_feat_dim + self.glob_feat_dim

    @property
    def hist_token_dim(self) -> int:
        return self.obs_dim + self.action_dim  # 99


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self._rms_op = None
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, matrix=None, parts=1):
        if self._rms_op is not None:
            fused = _bf16.norm(self._rms_op, x, self.weight, self.eps, matrix, parts)
            if fused is not None:
                return fused
        norm_sq = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x * torch.rsqrt(norm_sq + self.eps).to(x.dtype)
        out = out * self.weight
        if matrix is None:
            return out
        return tuple(F.linear(out, w) for w in matrix.chunk(parts))


def _rope_tables(positions, head_size, theta):
    half = head_size // 2
    freq = 1.0 / theta ** (torch.arange(half, device=positions.device, dtype=torch.float32) / half)
    angles = positions[:, None] * freq
    return angles.cos(), angles.sin()


def _apply_rope(x, positions, theta=10000.0):
    """Rotate pairs by signed offsets, sharing the tables across heads and layers."""
    if torch.is_tensor(positions):
        positions = _rope_tables(positions.to(x.device), x.shape[-1], theta)
    cos, sin = (entry.to(x.dtype) for entry in positions)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.register_buffer("_gate_up", None, persistent=False)
        self._gate_op = None

    def forward(self, x: torch.Tensor, norm=None) -> torch.Tensor:
        if norm is not None:
            gate, up = norm(x, self._gate_up, 2)
            fused = _bf16.gate(self._gate_op, gate, up)
            return self.w_down(fused if fused is not None else F.silu(gate) * up)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class RoleSubLayer(nn.Module):
    """Role-specific parameters for one MoT layer (Pre-RMSNorm, QKV/O projections, SwiGLU FFN)."""

    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=eps)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.register_buffer("_qkv", None, persistent=False)
        self.norm2 = RMSNorm(d_model, eps=eps)
        self.ffn = SwiGLU(d_model, d_ff)

    def qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._qkv is not None:
            return self.norm1(x, self._qkv, 3)
        h = self.norm1(x)
        return self.w_q(h), self.w_k(h), self.w_v(h)

    def out_and_ffn(self, x: torch.Tensor, attn_out: torch.Tensor) -> torch.Tensor:
        x = x + self.w_o(attn_out)
        if self.ffn._gate_up is not None:
            return x + self.ffn(x, self.norm2)
        x = x + self.ffn(self.norm2(x))
        return x


class MoTLayer(nn.Module):
    """One Mixture-of-Transformers layer with 3 parallel role weight sets: ctx, wm, act."""

    def __init__(self, cfg: WAVConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.rope_theta = cfg.rope_theta
        self._rope_op = self._heads_op = None
        self.ctx = RoleSubLayer(cfg.d_model, cfg.d_ff, eps=cfg.eps)
        self.wm = RoleSubLayer(cfg.d_model, cfg.d_ff, eps=cfg.eps)
        self.act = RoleSubLayer(cfg.d_model, cfg.d_ff, eps=cfg.eps)

    def _get_role(self, role: str) -> RoleSubLayer:
        return {"ctx": self.ctx, "wm": self.wm, "act": self.act}[role]

    def _rotate(self, x, positions):
        if self._rope_op is not None:
            fused = _bf16.rotate(self._rope_op, x, positions)
            if fused is not None:
                return fused
        return _apply_rope(x, positions, self.rope_theta)

    def _split_heads(self, t: torch.Tensor) -> torch.Tensor:
        B, L, D = t.shape
        return t.view(B, L, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, t: torch.Tensor) -> torch.Tensor:
        B, H, L, Dh = t.shape
        return t.transpose(1, 2).contiguous().view(B, L, H * Dh)

    def forward_groups(
        self,
        xs: Tuple[torch.Tensor, ...],
        roles: Tuple[str, ...],
        rope_pos: Tuple[Optional[torch.Tensor], ...],
        attn_mask: torch.Tensor,
        return_kv: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, ...], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run joint masked attention over an ordered tuple of token groups with role-specific weights.

        Args:
            xs: tuple of tensors (B, L_g, D) for each group g
            roles: tuple of role names (ctx, wm, act) matching xs
            rope_pos: tuple of 1D offset tensors (L_g,) or None (no rotation / offset 0)
            attn_mask: boolean mask (L_total, L_total), True = attend, False = mask out
            return_kv: if True, also return concatenated post-RoPE (K, V) of shape (B, H, L_total, Dh)
        """
        return self._groups(xs, roles, rope_pos, attn_mask, return_kv)

    def _join(self, groups, rope, frozen):
        if frozen and self._heads_op is not None:
            joined = _heads.join(self._heads_op, groups, rope)
            if joined is not None:
                return joined
        heads = []
        for triple, pos in zip(groups, rope, strict=True):
            q, k, v = map(self._split_heads, triple)
            if pos is not None:
                q, k = self._rotate(q, pos), self._rotate(k, pos)
            heads.append((q, k, v))
        return tuple(torch.cat(t, dim=2) for t in zip(*heads, strict=True))

    def _groups(self, xs, roles, rope_pos, attn_mask, return_kv, morph=None, old_only=False, paired=False):
        groups = []
        lengths = [x.shape[1] for x in xs]
        for i, (x, role) in enumerate(zip(xs, roles, strict=True)):
            triple = morph["qkv"] if i == 0 and morph else self._get_role(role).qkv(x)
            if i == 0 and morph is not None and not morph:
                morph["qkv"] = tuple(x.detach() for x in triple)
            groups.append(triple)

        if paired:
            # The action keeps its own attention call and never enters state attention.
            state, action = zip(*(x.split(1, dim=1) for x in groups[-1]), strict=True)
            groups[-1] = state
            q_action, k_action, v_action = map(self._split_heads, action)
        Q, K, V = self._join(groups, rope_pos, morph is not None)

        attn = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
        attn_merged = self._merge_heads(attn)  # (B, L_tot, D)

        if paired:
            query = F.scaled_dot_product_attention(
                q_action, torch.cat((K, k_action), dim=2), torch.cat((V, v_action), dim=2))
            attn_merged = torch.cat((attn_merged, self._merge_heads(query)), 1)

        outs = []
        # The groups partition the token dimension. One split also gives
        # autograd one concatenation instead of one scatter per group.
        chunks = attn_merged.split(lengths, dim=1)
        for i, (x, role, chunk) in enumerate(zip(xs, roles, chunks, strict=True)):
            if old_only and i != 1 and not (paired and i == 3):
                outs.append(None)
                continue
            if i == 0 and morph is not None and "out" in morph:
                outs.append(morph["out"])
                continue
            result = self._get_role(role).out_and_ffn(x, chunk)
            if i == 0 and morph is not None:
                morph["out"] = result.detach()
            outs.append(result)

        kv = (K, V) if return_kv else None
        return tuple(outs), kv

    def forward_single_query_with_kv(
        self,
        x_q: torch.Tensor,
        role: str,
        kv_ctx: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Pass 2 KV-reuse: run a single query group (e.g. Q_s) attending to cached context KV + itself."""
        sub = self._get_role(role)
        q, k, v = sub.qkv(x_q)
        qh = self._split_heads(q)
        kh = self._split_heads(k)
        vh = self._split_heads(v)
        # Q_s has temporal offset 0 -> identity RoPE
        K = torch.cat((kv_ctx[0], kh), dim=2)
        V = torch.cat((kv_ctx[1], vh), dim=2)
        attn = F.scaled_dot_product_attention(qh, K, V)
        attn_merged = self._merge_heads(attn)
        return sub.out_and_ffn(x_q, attn_merged)


class MorphologyEncoder(nn.Module):
    """Hierarchical physical descriptor encoder (SPEC.md Section 3.1).

    Maps kappa_r (B, 722) -> per-slot embeddings e_j (B, 31, 256) and global tokens M (B, 4, 256).
    Policy-side morphology tokens M_act (B, 4, 256) live in the Action role so they can be kept separate
    from Context role freezing if desired.
    """

    def __init__(self, cfg: WAVConfig):
        super().__init__()
        self.num_slots = cfg.num_slots
        self.slot_feat_dim = cfg.slot_feat_dim
        self.glob_feat_dim = cfg.glob_feat_dim
        self.d_model = cfg.d_model
        self.num_morph_tokens = cfg.num_morph_tokens

        self.slot_mlp = nn.Sequential(
            nn.Linear(cfg.slot_feat_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.slot_norm = RMSNorm(cfg.d_model, eps=cfg.eps)

        glob_in = cfg.d_model + cfg.glob_feat_dim  # 265
        self.glob_ctx_proj = nn.Sequential(
            nn.Linear(glob_in, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.num_morph_tokens * cfg.d_model),
        )

    def forward(self, kappa_r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            kappa_r: (B, 722)
        Returns:
            e_j: (B, 31, D) masked per-slot embeddings
            m_mask: (B, 31) binary existence mask
            M_ctx: (B, 4, D) global morphology tokens for Context role
            glob_in: (B, 265) [masked_mean(e_j), kappa_glob] shared input for M_act & Value head
        """
        B = kappa_r.shape[0]
        slot_len = self.num_slots * self.slot_feat_dim
        slot_feats = kappa_r[:, :slot_len].view(B, self.num_slots, self.slot_feat_dim)
        glob_feats = kappa_r[:, slot_len:]
        m_mask = slot_feats[..., 0]  # (B, 31) existence flag in {0, 1}

        e_raw = self.slot_norm(self.slot_mlp(slot_feats))
        e_j = e_raw * m_mask.unsqueeze(-1)

        denom = m_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        e_mean = e_j.sum(dim=1) / denom  # (B, D)
        glob_in = torch.cat((e_mean, glob_feats), dim=-1)  # (B, 265)
        M_ctx = self.glob_ctx_proj(glob_in).view(B, self.num_morph_tokens, self.d_model)
        return e_j, m_mask, M_ctx, glob_in


class SlotActionHead(nn.Module):
    """Slot-conditioned hypernetwork action readout (Eq. 1, SPEC.md Section 3.3).

    a_{t,j} = m_j * ( <h_a, w_j + (1/D) W e_j> + b_j + (1/D) <c, e_j> )
    """

    def __init__(self, num_slots: int, d_model: int):
        super().__init__()
        self.num_slots = num_slots
        self.d_model = d_model
        self.w_slot = nn.Parameter(torch.randn(num_slots, d_model) * (0.02 / (d_model ** 0.5)))
        self.b_slot = nn.Parameter(torch.zeros(num_slots))
        self.W = nn.Parameter(torch.randn(d_model, d_model) * 0.02)
        self.c = nn.Parameter(torch.zeros(d_model))

    def forward(self, h_a: torch.Tensor, e_j: torch.Tensor, m_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_a: (B, D) final action-query hidden state
            e_j: (B, 31, D) per-slot physical embeddings
            m_mask: (B, 31) binary slot mask
        Returns:
            a_t: (B, 31) canonical joint PD offset targets with absent slots strictly zeroed
        """
        inv_d = 1.0 / float(self.d_model)
        # (1/D) W e_j: e_j @ W^T -> (B, 31, D)
        w_eff = self.w_slot.unsqueeze(0) + inv_d * F.linear(e_j, self.W)
        dot_term = (h_a.unsqueeze(1) * w_eff).sum(dim=-1)  # (B, 31)
        bias_term = self.b_slot.unsqueeze(0) + inv_d * (e_j * self.c.view(1, 1, -1)).sum(dim=-1)
        return m_mask * (dot_term + bias_term)


class ValueHead(nn.Module):
    """Privilege-free Value MLP (~0.9M params, SPEC.md Section 3.3).

    Reads pooled context H_old + current proprioception + estimated base state +
    reference summary + morphology summary. Never reads privileged xi.
    """

    def __init__(self, cfg: WAVConfig):
        super().__init__()
        in_dim = (
            cfg.d_model          # pooled H_old (256)
            + cfg.obs_dim        # current o_t (68)
            + cfg.base_state_dim # estimated base state S (4)
            + cfg.ref_frame_dim  # current/pooled reference g_t (158)
            + cfg.d_model + cfg.glob_feat_dim  # morph summary [e_mean, kappa_glob] (265)
        )  # total = 751
        h = cfg.value_hidden  # 512 -> ~0.91M params
        self.fc1 = nn.Linear(in_dim, h)
        self.n1 = RMSNorm(h, eps=cfg.eps)
        self.fc2 = nn.Linear(h, h)
        self.n2 = RMSNorm(h, eps=cfg.eps)
        self.fc3 = nn.Linear(h, h)
        self.n3 = RMSNorm(h, eps=cfg.eps)
        self.out = nn.Linear(h, 1)

    def forward(
        self,
        h_old_pooled: torch.Tensor,
        obs_curr: torch.Tensor,
        base_state: torch.Tensor,
        ref_frames: torch.Tensor,
        morph_summary: torch.Tensor,
    ) -> torch.Tensor:
        ref_summary = ref_frames.mean(dim=1) if ref_frames.ndim == 3 else ref_frames
        x = torch.cat((h_old_pooled, obs_curr, base_state, ref_summary, morph_summary), dim=-1)
        x = F.silu(self.n1(self.fc1(x)))
        x = F.silu(self.n2(self.fc2(x)))
        x = F.silu(self.n3(self.fc3(x)))
        return self.out(x).squeeze(-1)


class AuxSysIDDecoder(nn.Module):
    """Pretraining-only auxiliary dynamics decoder (SPEC.md Section 3.3-3.4).

    Predicts hidden dynamics xi from pooled H_old during pretraining (beta=0.1).
    Completely discarded / never invoked during deployment and target adaptation (beta=0).
    """

    def __init__(self, d_model: int, xi_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, xi_dim),
        )

    def forward(self, h_old_pooled: torch.Tensor) -> torch.Tensor:
        return self.net(h_old_pooled)


class WAVTransformer(nn.Module):
    """Unified World-Action-Value (WAV) Mixture-of-Transformers model (~14.5M params)."""

    @classmethod
    def from_checkpoint(cls, checkpoint, device):
        """Accept either serialized config form and require an exact state-dict match."""
        cfg = checkpoint.get("wav_cfg", {})
        model = cls(WAVConfig(**cfg) if isinstance(cfg, dict) else cfg).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        return model

    def __init__(self, cfg: Optional[WAVConfig] = None):
        super().__init__()
        self.cfg = cfg if cfg is not None else WAVConfig()
        self._cache_mask = None
        c = self.cfg

        # ---- Context Role modules (~4.63M total incl. 4 MoT ctx layers) ----
        self.morph_encoder = MorphologyEncoder(c)
        self.hist_proj = nn.Linear(c.hist_token_dim, c.d_model)
        self.ctx_norm = RMSNorm(c.d_model, eps=c.eps)

        # ---- World-Model Role modules (~4.23M total incl. 4 MoT wm layers) ----
        self.base_state_proj = nn.Linear(c.base_state_dim, c.d_model)
        self.action_query_proj = nn.Linear(c.action_dim, c.d_model)
        self.wm_norm = RMSNorm(c.d_model, eps=c.eps)
        self.dynamics_head = nn.Linear(c.d_model, c.delta_dim)
        # Small non-zero init: near-zero initial deltas while preserving live gradients for tests
        nn.init.normal_(self.dynamics_head.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.dynamics_head.bias)
        # Output delta normalization stats (buffers; updated during pretraining, frozen during adaptation)
        self.register_buffer("delta_mean", torch.zeros(c.delta_dim))
        self.register_buffer("delta_std", torch.ones(c.delta_dim))

        # ---- Action Role modules (~4.64M total incl. 4 MoT act layers) ----
        glob_in = c.d_model + c.glob_feat_dim
        self.glob_act_proj = nn.Sequential(
            nn.Linear(glob_in, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.num_morph_tokens * c.d_model),
        )
        self.ref_proj = nn.Linear(c.ref_frame_dim, c.d_model)
        self.ref_pos_embed = nn.Parameter(torch.randn(1, c.ref_num_frames, c.d_model) * 0.02)
        self.action_query_token = nn.Parameter(torch.randn(1, 1, c.d_model) * 0.02)
        self.act_norm = RMSNorm(c.d_model, eps=c.eps)
        self.action_head = SlotActionHead(c.num_slots, c.d_model)

        # ---- 4 Shared-Sequence MoT Layers (each holds ctx / wm / act role weights) ----
        self.layers = nn.ModuleList([MoTLayer(c) for _ in range(c.n_layers)])

        # ---- Value Head (~0.91M) ----
        self.value_head = ValueHead(c)

        # ---- Auxiliary Pretraining-Only SysID Decoder (discarded at deployment/adaptation) ----
        self.aux_sysid_head = AuxSysIDDecoder(c.d_model, c.xi_dim)

        # Register static masks and RoPE temporal offset buffers
        self._register_static_buffers()

    def _register_static_buffers(self) -> None:
        c = self.cfg
        n_m = c.num_morph_tokens
        n_old = c.n_old_tokens
        n_rec = c.n_recent_tokens
        n_s = 1
        n_r = c.ref_num_frames + c.num_morph_tokens
        n_qa = 1
        n_qs = 1
        group_sizes = (n_m, n_old, n_rec, n_s, n_r, n_qa, n_qs)

        graphs = {
            "full_mask": range(7),
            "actor_mask": (0, 2, 4, 5),
            "wm_ctx_mask": (0, 1, 2, 3),
            "wm_full_mask": (0, 1, 2, 3, 6),
        }
        for name, ids in graphs.items():
            block = tuple(tuple(BLOCK_MASK_7X7[i][j] for j in ids) for i in ids)
            self.register_buffer(name, self._expand_block_mask(block, tuple(group_sizes[i] for i in ids)))

        self.register_buffer("pos_old", torch.tensor(H_OLD_OFFSETS, dtype=torch.float32))
        self.register_buffer("pos_recent", torch.tensor(H_RECENT_OFFSETS, dtype=torch.float32))

    def _rope(self, positions):
        # Keep token groups separate. Packing changes BF16 GEMM reduction order.
        return _rope_tables(positions, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_theta)

    @staticmethod
    def _expand_block_mask(
        block_mask: Tuple[Tuple[int, ...], ...], sizes: Tuple[int, ...]
    ) -> torch.Tensor:
        total = sum(sizes)
        mask = torch.zeros((total, total), dtype=torch.bool)
        r0 = 0
        for bi, sr in enumerate(sizes):
            c0 = 0
            for bj, sc in enumerate(sizes):
                if block_mask[bi][bj]:
                    mask[r0 : r0 + sr, c0 : c0 + sc] = True
                c0 += sc
            r0 += sr
        return mask

    # ------------------------------------------------------------------
    # Parameter grouping & freezing helpers (for exact role-wise updates)
    # ------------------------------------------------------------------
    def context_parameters(self):
        yield from self.morph_encoder.parameters()
        yield from self.hist_proj.parameters()
        yield from self.ctx_norm.parameters()
        for layer in self.layers:
            yield from layer.ctx.parameters()

    def world_model_parameters(self):
        yield from self.base_state_proj.parameters()
        yield from self.action_query_proj.parameters()
        yield from self.wm_norm.parameters()
        yield from self.dynamics_head.parameters()
        for layer in self.layers:
            yield from layer.wm.parameters()

    def calibration_parameters(self, train_context=True):
        """Preserve optimizer order and exclude the privileged SysID head."""
        if train_context:
            yield from self.context_parameters()
        yield from self.world_model_parameters()

    def action_parameters(self):
        yield from self.glob_act_proj.parameters()
        yield from self.ref_proj.parameters()
        yield self.ref_pos_embed
        yield self.action_query_token
        yield from self.act_norm.parameters()
        yield from self.action_head.parameters()
        for layer in self.layers:
            yield from layer.act.parameters()

    def value_parameters(self):
        yield from self.value_head.parameters()

    def aux_sysid_parameters(self):
        yield from self.aux_sysid_head.parameters()

    def set_role_trainable(
        self,
        context: bool = True,
        world_model: bool = True,
        action: bool = True,
        value: bool = True,
        aux_sysid: bool = False,
    ) -> None:
        """Toggle requires_grad cleanly by role."""
        for p in self.context_parameters():
            p.requires_grad_(context)
        for p in self.world_model_parameters():
            p.requires_grad_(world_model)
        for p in self.action_parameters():
            p.requires_grad_(action)
        for p in self.value_parameters():
            p.requires_grad_(value)
        for p in self.aux_sysid_parameters():
            p.requires_grad_(aux_sysid)

    def parameter_counts(self) -> Dict[str, int]:
        cnt = lambda it: sum(p.numel() for p in it)  # noqa: E731
        ctx = cnt(self.context_parameters())
        wm = cnt(self.world_model_parameters())
        act = cnt(self.action_parameters())
        val = cnt(self.value_parameters())
        aux = cnt(self.aux_sysid_parameters())
        return {
            "context": ctx,
            "world_model": wm,
            "action": act,
            "shared_sequence": ctx + wm + act,
            "value": val,
            "wav_total": ctx + wm + act + val,
            "aux_sysid_pretrain_only": aux,
        }

    # ------------------------------------------------------------------
    # Forward paths
    # ------------------------------------------------------------------
    def _build_ref_tokens(self, ref_frames: torch.Tensor, glob_in: torch.Tensor) -> torch.Tensor:
        B = ref_frames.shape[0]
        c = self.cfg
        m_act = self.glob_act_proj(glob_in).view(B, c.num_morph_tokens, c.d_model)
        r_tok = self.ref_proj(ref_frames) + self.ref_pos_embed
        return torch.cat((r_tok, m_act), dim=1)  # (B, ref_num_frames + 4, D)

    def forward_actor(
        self,
        kappa_r: torch.Tensor,
        h_recent: torch.Tensor,
        ref_frames: torch.Tensor,
    ) -> torch.Tensor:
        """Deployment / actor-only forward pass (3.2 ms CPU graph).

        Runs ONLY [M, H_recent, R, Q_a] — mathematically identical to the full 7-group pass
        for action prediction, with zero access to H_old, S, Q_s, or any privileged input.

        Args:
            kappa_r: (B, 722)
            h_recent: (B, 10, 99) recent 10 steps of [o_i, a_{i-1}]
            ref_frames: (B, 6, ref_frame_dim) future reference window g_t
        Returns:
            a_t: (B, 31) canonical PD offset action with empty slots masked to 0
        """
        B = kappa_r.shape[0]
        e_j, m_mask, M_ctx, glob_in = self.morph_encoder(kappa_r)
        t_rec = self.hist_proj(h_recent)
        t_ref = self._build_ref_tokens(ref_frames, glob_in)
        t_qa = self.action_query_token.expand(B, -1, -1)

        xs = (M_ctx, t_rec, t_ref, t_qa)
        roles = ("ctx", "ctx", "act", "act")
        rope = (None, self._rope(self.pos_recent), None, None)

        for layer in self.layers:
            xs, _ = layer.forward_groups(xs, roles, rope, self.actor_mask, return_kv=False)

        h_a = self.act_norm(xs[3].squeeze(1))  # (B, D)
        return self.action_head(h_a, e_j, m_mask)

    def encode_wm_context(
        self,
        kappa_r: torch.Tensor,
        h_old: torch.Tensor,
        h_recent: torch.Tensor,
        base_state: torch.Tensor,
    ) -> Dict[str, object]:
        """Pass 1 of World-Model / Value: encode [M, H_old, H_recent, S] and cache per-layer KV.

        Returns a dict containing:
            - kv_cache: list of 4 (K, V) tuples for Pass 2 KV-reuse
            - h_old_pooled: (B, D) pooled dynamics-aware context for ValueHead & AuxSysID
            - e_j: (B, 31, D), m_mask: (B, 31), morph_summary: (B, 265)
        """
        return self._encode_context(h_old, h_recent, base_state, *self._fixed_context(kappa_r))

    def _fixed_context(self, kappa_r):
        morphology = self.morph_encoder(kappa_r)
        old, recent = self._rope(self.pos_old), self._rope(self.pos_recent)
        if kappa_r.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            old = tuple(x.to(dtype) for x in old)
            recent = tuple(x.to(dtype) for x in recent)
        return morphology, (None, old, recent, None)

    def _encode_context(self, h_old, h_recent, base_state, morphology, rope, cache=None, action=None):
        e_j, m_mask, M_ctx, glob_in = morphology
        t_old = self.hist_proj(h_old)
        t_rec = self.hist_proj(h_recent)
        t_s = self.base_state_proj(base_state).unsqueeze(1)  # (B, 1, D)

        if action is not None:
            query = self.action_query_proj(action * m_mask).unsqueeze(1)
            t_s = torch.cat((t_s, query), dim=1)
        xs = (M_ctx, t_old, t_rec, t_s)
        roles = ("ctx", "ctx", "ctx", "wm")
        kv_cache = []
        for i, layer in enumerate(self.layers):
            # Last layer consumers read only the old-token output and the pre-attention KV.
            fixed = cache[i] if cache is not None else None
            xs, kv = layer._groups(xs, roles, rope, self.wm_ctx_mask, True, fixed,
                                   old_only=i + 1 == len(self.layers), paired=action is not None)
            kv_cache.append(kv)

        h_old_out = self.ctx_norm(xs[1])  # (B, 8, D)
        h_old_pooled = h_old_out.mean(dim=1)  # (B, D)
        result = {
            "kv_cache": kv_cache,
            "h_old_pooled": h_old_pooled,
            "e_j": e_j,
            "m_mask": m_mask,
            "morph_summary": glob_in,
        }

        if action is not None:
            h_s = self.wm_norm(xs[3][:, 1].contiguous())
            result["delta"] = self.dynamics_head(h_s) * self.delta_std + self.delta_mean
        return result

    def prepare_frozen_context(self):
        """Validate the actual checkpoint mask once, outside of CUDA capture."""
        m = self.cfg.num_morph_tokens
        mask = self.wm_ctx_mask
        self._cache_mask = None
        if not mask.is_inference() and not mask[:m, m:].any():
            self._cache_mask = (id(mask), mask._version)

    def frozen_step(self, kappa_r):
        """Cache M only while it cannot read history or carry a trainable adjoint."""
        if self._cache_mask is None or kappa_r.requires_grad:
            return None
        if self._cache_mask != (id(self.wm_ctx_mask), self.wm_ctx_mask._version):
            return None
        if torch.is_grad_enabled() and any(p.requires_grad for p in self.context_parameters()):
            return None
        morphology, rope = self._fixed_context(kappa_r)
        cache = [{} for _ in self.layers]
        paired = (bool(self.layers) and self.layers[0].wm._qkv is not None and len(kappa_r) == 32
                  and os.getenv("URA_PACK_QUERY", "1") == "1")

        def step(old, recent, base, action):
            if paired:
                return self._encode_context(old, recent, base, morphology, rope, cache, action)
            context = self._encode_context(old, recent, base, morphology, rope, cache)
            context["delta"] = self.predict_delta_from_cache(context, action)
            return context

        return step

    def predict_delta_from_cache(
        self,
        wm_ctx: Dict[str, object],
        action: torch.Tensor,
        denormalize: bool = True,
    ) -> torch.Tensor:
        """Pass 2 of World-Model (KV reuse): inject Q_s = Lin(a_t) -> predict 74-D state delta.

        Gradients flow cleanly from delta -> Q_s -> action -> external or internal policy!
        """
        m_mask: torch.Tensor = wm_ctx["m_mask"]  # type: ignore[assignment]
        masked_act = action * m_mask
        x_qs = self.action_query_proj(masked_act).unsqueeze(1)  # (B, 1, D)
        kv_cache = wm_ctx["kv_cache"]  # type: ignore[assignment]
        for layer, kv in zip(self.layers, kv_cache):
            x_qs = layer.forward_single_query_with_kv(x_qs, "wm", kv)
        h_s = self.wm_norm(x_qs.squeeze(1))  # (B, D)
        delta_norm = self.dynamics_head(h_s)  # (B, 74)
        if denormalize:
            return delta_norm * self.delta_std + self.delta_mean
        return delta_norm

    def forward_wm_step(
        self,
        kappa_r: torch.Tensor,
        h_old: torch.Tensor,
        h_recent: torch.Tensor,
        base_state: torch.Tensor,
        action: torch.Tensor,
        denormalize: bool = True,
        return_sysid: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Single convenience call for WM prediction (+ optional pretraining SysID).

        Note: return_sysid MUST be False during deployment and target adaptation (beta=0).
        """
        ctx = self.encode_wm_context(kappa_r, h_old, h_recent, base_state)
        delta = self.predict_delta_from_cache(ctx, action, denormalize=denormalize)
        out: Dict[str, torch.Tensor] = {
            "delta": delta,
            "h_old_pooled": ctx["h_old_pooled"],  # type: ignore[dict-item]
            "morph_summary": ctx["morph_summary"],  # type: ignore[dict-item]
            "m_mask": ctx["m_mask"],  # type: ignore[dict-item]
        }
        if return_sysid:
            out["xi_hat"] = self.aux_sysid_head(ctx["h_old_pooled"])  # type: ignore[arg-type]
        return out

    def forward_value(
        self,
        h_old_pooled: torch.Tensor,
        obs_curr: torch.Tensor,
        base_state: torch.Tensor,
        ref_frames: torch.Tensor,
        morph_summary: torch.Tensor,
    ) -> torch.Tensor:
        """Compute privilege-free scalar state value V(s_t) from pooled H_old context."""
        return self.value_head(h_old_pooled, obs_curr, base_state, ref_frames, morph_summary)

    def forward_full(
        self,
        kappa_r: torch.Tensor,
        h_old: torch.Tensor,
        h_recent: torch.Tensor,
        base_state: torch.Tensor,
        ref_frames: torch.Tensor,
        action_for_wm: Optional[torch.Tensor] = None,
        denormalize: bool = True,
        return_sysid: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Full unified 7-group pass using the exact 7x7 block attention mask.

        Executes Pass 1 (all 7 groups, or Q_s with dummy/provided action) to produce action a_t,
        value V, and Pass 2 (with Q_s = Lin(a_t) if action_for_wm is None) to produce delta_s.
        Useful for exact mask-isolation verification and joint pretraining.
        """
        B = kappa_r.shape[0]
        e_j, m_mask, M_ctx, glob_in = self.morph_encoder(kappa_r)
        t_old = self.hist_proj(h_old)
        t_rec = self.hist_proj(h_recent)
        t_s = self.base_state_proj(base_state).unsqueeze(1)
        t_ref = self._build_ref_tokens(ref_frames, glob_in)
        t_qa = self.action_query_token.expand(B, -1, -1)

        init_act = (
            action_for_wm * m_mask
            if action_for_wm is not None
            else torch.zeros(B, self.cfg.action_dim, device=kappa_r.device, dtype=kappa_r.dtype)
        )
        t_qs = self.action_query_proj(init_act).unsqueeze(1)

        xs = (M_ctx, t_old, t_rec, t_s, t_ref, t_qa, t_qs)
        roles = ("ctx", "ctx", "ctx", "wm", "act", "act", "wm")
        rope = (None, self.pos_old, self.pos_recent, None, None, None, None)

        # Save WM context KVs from groups 0..3 so Pass 2 is exact and cheap if action_for_wm is None
        wm_ctx_len = (
            self.cfg.num_morph_tokens + self.cfg.n_old_tokens + self.cfg.n_recent_tokens + 1
        )
        kv_cache = []
        for layer in self.layers:
            xs, kv = layer.forward_groups(xs, roles, rope, self.full_mask, return_kv=True)
            assert kv is not None
            kv_cache.append((kv[0][:, :, :wm_ctx_len, :], kv[1][:, :, :wm_ctx_len, :]))

        h_old_pooled = self.ctx_norm(xs[1]).mean(dim=1)
        h_a = self.act_norm(xs[5].squeeze(1))
        a_t = self.action_head(h_a, e_j, m_mask)

        if action_for_wm is not None:
            h_s = self.wm_norm(xs[6].squeeze(1))
            delta_norm = self.dynamics_head(h_s)
            delta = delta_norm * self.delta_std + self.delta_mean if denormalize else delta_norm
        else:
            wm_ctx = {"kv_cache": kv_cache, "m_mask": m_mask}
            delta = self.predict_delta_from_cache(wm_ctx, a_t, denormalize=denormalize)

        obs_curr = h_recent[:, -1, : self.cfg.obs_dim]
        value = self.forward_value(h_old_pooled, obs_curr, base_state, ref_frames, glob_in)

        out: Dict[str, torch.Tensor] = {
            "action": a_t,
            "delta": delta,
            "value": value,
            "h_old_pooled": h_old_pooled,
            "morph_summary": glob_in,
        }
        if return_sysid:
            out["xi_hat"] = self.aux_sysid_head(h_old_pooled)
        return out
