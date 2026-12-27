"""Differentiable policy rollouts with a frozen world model and detached critic targets."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ura import _rotations
from ura.interfaces import WAVState, history_groups, integrate_state
from .external_policy_bridge import compute_pm_goal_from_ref
from .rewards import compute_imagined_return, compute_td_lambda_targets, compute_tracking_reward_and_done


def _pm_targets(env, frames, slots):
    """Evaluate the fixed goal sequence in one pass. Only imagined observations are recurrent."""
    ref = env.get_reference_frames(frames)
    pos, rot = ref["root_pos"], ref["root_R"]
    goals = compute_pm_goal_from_ref(
        pos[:-1],
        rot[:-1],
        pos[1:],
        rot[1:],
        ref["root_lin_vel_w"][1:],
        ref["root_ang_vel_w"][1:],
        ref["q_slot"][1:].index_select(-1, slots),
        ref["qd_slot"][1:].index_select(-1, slots),
    )
    return rot[:-1], goals


@torch.no_grad()
def encode_pm_motion(env, bridge, width):
    """Encode immutable goals in the same row groups used by the frozen motion encoder."""
    if width != 32 or bridge.pi.xattn or bridge.pi_init.xattn:
        return None
    ends = env.reference.ends
    count = len(env.reference.joints)
    frame = torch.arange(count, device=ends.device)
    following = torch.minimum(frame + 1, ends[torch.searchsorted(ends, frame)])
    rotations, goals = _pm_targets(env, torch.stack((frame, following)), bridge.native_to_slot)
    padded = F.pad(goals[0], (0, 0, 0, -count % width))
    # Joining rows changes the FP32 GEMM kernel even for a frozen encoder.
    latent = torch.cat([bridge.pi.encode(x) for x in padded.split(width)])[:count]
    return rotations[0], goals[0], latent


def _base_noise(base, cfg, scale):
    if cfg.imag_height_noise <= 0 and cfg.imag_vel_noise <= 0:
        return base
    noise = torch.zeros_like(base)
    noise[:, 0] = torch.randn(len(base), device=base.device) * (cfg.imag_height_noise / scale)
    noise[:, 1:] = torch.randn(len(base), 3, device=base.device) * (cfg.imag_vel_noise / scale)
    return base + noise


def _score(bodies, ref, morph, frame, shift, q, action, prior, cfg, forcing):
    bp, bq, _, bv, bw = bodies
    return compute_tracking_reward_and_done(
        bp,
        bq,
        bv,
        bw,
        *ref.targets(frame, shift),
        q,
        morph.q_lo_slot,
        morph.q_hi_slot,
        action,
        prior,
        morph.slot_mask,
        morph.length_scale,
        cfg,
        forcing,
    )[:2]


def _trajectory_reward(fk, ref, morph, frames, shift, rows, cfg, forcing):
    """Score all steps together. Only the state and action recur in time."""
    horizon, width = frames.shape
    *fields, q, actions, priors = map(torch.cat, zip(*rows, strict=True))
    bodies = fk.trajectory_bodies(fields)
    if shift is not None:
        shift = shift.repeat(horizon, 1, 1)
    rewards, dones = _score(bodies, ref, morph, frames.flatten(), shift, q, actions, priors, cfg, forcing)
    return rewards.view(horizon, width), dones.view(horizon, width)


class _FrozenRollout(torch.nn.Module):
    """Cast frozen linear weights once per rollout instead of once per layer invocation."""

    def __init__(self, wav):
        super().__init__()
        self.wav = wav

    def forward(self, *args):
        return _unroll(self.wav, *args)

    def _pack(self, params):
        for i in range(len(self.wav.layers)):
            for role in ("wm", "ctx"):
                prefix = f"wav.layers.{i}.{role}."
                params[prefix + "_qkv"] = torch.cat([params[prefix + f"w_{k}.weight"] for k in "qkv"])
                params[prefix + "ffn._gate_up"] = torch.cat([
                    params[prefix + f"ffn.w_{k}.weight"] for k in ("gate", "up")
                ])

    def run(self, *args):
        # Do not convert RMSNorm, the state buffers or the FP32 critic update.
        # Capture these casts inside the graph so calibration changes are visible.
        used = set(self.wav.calibration_parameters()) | set(self.wav.value_parameters())
        params = {
            f"{name}.{key}": param.bfloat16()
            for name, layer in self.named_modules() if isinstance(layer, torch.nn.Linear)
            for key, param in layer.named_parameters() if param in used and not param.requires_grad
        }
        cfg = self.wav.cfg
        if (getattr(self.wav, "_rotations", None) is not None and len(args[2]["state_0"]) == 32
                and (cfg.d_model, cfg.d_ff) == (256, 1024) and not any(p.requires_grad for p in used)):
            self._pack(params)
        return torch.func.functional_call(self, params, args)


def imagine(wav, env, fk, starts, cfg, reward_cfg, bridge=None, *, pretraining=False, motion=None):
    args = env, fk, starts, cfg, reward_cfg, bridge, pretraining, motion
    if not pretraining and bridge is not None and cfg.use_bf16 and starts["state_0"].is_cuda:
        with _rotations.using(getattr(wav, "_rotations", None)):
            return _FrozenRollout(wav).run(*args)
    return _unroll(wav, *args)


def _unroll(wav, env, fk, starts, cfg, reward_cfg, bridge, pretraining, motion):
    """Batch fixed goals, preserving the per-step gradient order of state, reward and history."""
    morph, ref = env.morph, env.reference
    scale, mask = morph.length_scale, morph.slot_mask
    start = starts["frame_idx"]
    end = ref.ends[starts["clip_id"]]
    horizon = cfg.imag_horizon
    clock = start + torch.arange(horizon + 1, device=start.device)[:, None]
    frames = torch.minimum(clock, end)
    descriptors = morph.kappa.expand(len(start), -1)
    forcing = "none" if pretraining else cfg.reference_forcing
    use_value = cfg.mode != "no_value"
    state = WAVState.unpack_vector(starts["state_0"])
    shift = None
    if not pretraining and cfg.anchor_imag_start_xy and forcing == "none":
        shift = ref.anchor(start, state)
    obs, actions = starts["obs_hist"], starts["act_hist"]
    previous = starts["a_prev_0"]
    latents = None
    if motion is not None:
        rotations, goals, latents = (x[frames[:-1]] for x in motion)
    elif bridge is not None:
        rotations, goals = _pm_targets(env, frames, bridge.native_to_slot)
    if bridge is not None:
        pm_history = starts["pm_obs_hist"]
    rewards, dones, inputs, penalties, estimates = [], [], [], [], []

    batch_scores = bridge is not None and start.is_cuda and len(start) == 32
    rows = []
    step = None
    if batch_scores and not pretraining:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
            step = wav.frozen_step(descriptors)
    for t in range(horizon):
        window = ref.window(frames[t], end, state, morph, shift, forcing)
        old, recent = history_groups(obs, actions)
        base = state.base_state_token(scale)
        # Preserve the original random stream: pretraining perturbs the base before the
        # action and scores the perturbed command. Adaptation scores the clean command.
        if pretraining:
            noisy = _base_noise(base, cfg, scale)
        if bridge is None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                command = wav.forward_actor(descriptors, recent, window).float()
        else:
            if t:
                pm_obs = bridge.reconstruct_pm_obs(state, previous, rotations[t])
                pm_history = torch.cat((pm_history[:, 1:], pm_obs[:, None]), 1)
            z = latents[t] if latents is not None else None
            command, _ = bridge.forward_canonical(pm_history, goals[t], latent=z)
            if cfg.alpha_bc > 0:
                penalties.append(bridge.bc_anchor_loss(pm_history, goals[t], command, latent=z))
        action = command
        if cfg.imag_action_noise > 0:
            action = (command + torch.randn_like(command) * cfg.imag_action_noise) * mask
        if not pretraining:
            noisy = _base_noise(base, cfg, scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
            if step is None:
                out = wav.forward_wm_step(descriptors, old, recent, noisy, action)
            else:
                out = step(old, recent, noisy, action)
        if use_value:
            current = state.proprio_obs() if pretraining else obs[:, -1]
            features = out["h_old_pooled"].float(), current, base, window, out["morph_summary"].float()
            inputs.append(tuple(x.detach() for x in features))
            # Preserve the per-step GEMM layout used by the checkpoint. Merging
            # time and batch here shifts BF16 value predictions by up to 4.
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
                estimates.append(wav.forward_value(*features).float())
        state = integrate_state(state, out["delta"].float(), mask)
        scored = action if pretraining else command
        if batch_scores:
            fields = fk.trajectory_row(state)
            # Keep the joint-limit and action-rate adjoints separate from FK.
            rows.append(fields + tuple(x.view_as(x) for x in (state.q, scored, previous)))
        else:
            bodies = fk.forward_state_with_vel(state)
            reward, done = _score(bodies, ref, morph, frames[t + 1], shift, state.q, scored, previous, reward_cfg, forcing)
            rewards.append(reward)
            dones.append(done)
        previous = scored
        obs = torch.cat((obs[:, 1:], state.proprio_obs()[:, None]), 1)
        actions = torch.cat((actions[:, 1:], action[:, None]), 1)

    if batch_scores:
        rewards, dones = _trajectory_reward(
            fk, ref, morph, frames[1:], shift, rows, reward_cfg, forcing,
        )
    else:
        rewards, dones = torch.stack(rewards), torch.stack(dones)
    terminal = next_values = critic = None
    if use_value:
        window = ref.window(frames[-1], end, state, morph, shift, forcing)
        old, recent = history_groups(obs, actions)
        base = state.base_state_token(scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.use_bf16):
            ctx = wav.encode_wm_context(descriptors, old, recent, base)
            terminal = wav.forward_value(
                ctx["h_old_pooled"].float(),
                state.proprio_obs(),
                base,
                window,
                ctx["morph_summary"].float(),
            ).float()
        values = torch.stack(estimates)
        next_values = torch.cat((values[1:], terminal.detach()[None]))
        targets = compute_td_lambda_targets(rewards, dones, values, terminal, reward_cfg.gamma, reward_cfg.td_lambda)
        critic = inputs, targets

    returns, _, _ = compute_imagined_return(rewards, dones, terminal, reward_cfg.gamma, clock[1:] >= end, next_values)
    bc = torch.stack(penalties).mean() if penalties else returns.new_zeros(())
    return returns, bc, critic


def critic_loss(wav, critic, *, pretraining=False):
    """Keep each trainer's original reduction order for the value-network gradient."""
    inputs, targets = critic
    if pretraining:
        columns = [torch.cat(group, 0) for group in zip(*inputs)]
        return F.mse_loss(wav.forward_value(*columns).view_as(targets), targets)
    return F.mse_loss(torch.stack([wav.forward_value(*x) for x in inputs]), targets)
