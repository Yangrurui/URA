"""Open-loop prediction shared by simulation pretraining and target calibration."""

import torch

from ura.interfaces import WAVState, compute_state_delta, history_groups, integrate_state


def training_window(win, horizon):
    """Map the ring's history + future window to the target replay layout."""
    return {
        "obs_hist": win["obs"][:, :50],
        "act_hist": win["a_prev"][:, :50],
        "state_0": win["state_vec"][:, 49],
        "state_fut": win["state_vec"][:, 50 : 50 + horizon],
        "action_fut": win["action"][:, 49 : 49 + horizon],
    }


def _steps(wav, batch, kappa, mask, scale, bf16):
    """Roll forward from the anchor without feeding any future observations back in."""
    obs, actions = batch["obs_hist"], batch["act_hist"]
    state = WAVState.unpack_vector(batch["state_0"])
    descriptors = kappa.expand(len(obs), -1)
    step = None
    if obs.is_cuda and getattr(wav, "_cache_mask", None) is not None:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            step = wav.frozen_step(descriptors)
    for action in batch["action_fut"].unbind(1):
        old, recent = history_groups(obs, actions)
        base = state.base_state_token(scale)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if step is None:
                out = wav.forward_wm_step(descriptors, old, recent, base, action)
            else:
                out = step(old, recent, base, action)
        state = integrate_state(state, out["delta"].float(), mask)
        yield state, out["h_old_pooled"]
        obs = torch.cat((obs[:, 1:], state.proprio_obs().unsqueeze(1)), dim=1)
        actions = torch.cat((actions[:, 1:], action.unsqueeze(1)), dim=1)


def open_loop(wav, batch, kappa, mask, scale, bf16):
    trajectory = _steps(wav, batch, kappa, mask, scale, bf16)
    return torch.stack([state.pack_vector() for state, _ in trajectory], 1)


def prediction_loss(wav, batch, kappa, mask, scale, bf16):
    """Accumulate losses in time order, returning the initial context for the trainer."""
    weights = torch.cat((mask, mask, mask.new_ones(12)))
    denom = weights.sum()
    std = wav.delta_std.detach().clamp(min=1e-2)
    total = mask.new_zeros(())
    trajectory = _steps(wav, batch, kappa, mask, scale, bf16)
    for t, (state, context) in enumerate(trajectory):
        truth = WAVState.unpack_vector(batch["state_fut"][:, t])
        error = compute_state_delta(truth, state, mask)
        scaled = error.clone()
        scaled[:, 62:65] = error[:, 62:65] / scale
        scaled[:, 68:71] = error[:, 68:71] / scale
        normalized = scaled / std
        step_loss = (normalized * normalized * weights).sum(-1).mean() / denom
        total = total + step_loss
        if t == 0:
            first, initial = step_loss, context
    loss = total / batch["action_fut"].shape[1]
    return loss, first, initial


def _features(state, mask):
    return torch.cat(
        (
            state.q * mask,
            state.qd * mask,
            state.root_pos[..., 2:3],
            state.root_lin_vel,
            state.root_ang_vel,
            state.projected_gravity(),
        ),
        dim=-1,
    )


def prediction_metrics(predicted, batch, mask, horizons):
    result = {}
    for k in horizons:
        state = WAVState.unpack_vector(predicted[:, k - 1])
        truth = WAVState.unpack_vector(batch["state_fut"][:, k - 1])
        target = _features(truth, mask)
        variance = (target - target.mean(0)).square().sum().clamp(min=1e-6)
        result[f"nse_{k}"] = (_features(state, mask) - target).square().sum() / variance
        squared = (state.q - truth.q).square() * mask
        for part, slots in (("q", slice(None)), ("leg", slice(12))):
            active = mask[slots].sum().clamp(min=1)
            result[f"{part}_rmse_{k}"] = (squared[:, slots].sum(-1) / active).mean().sqrt()
    return dict(zip(result, torch.stack(tuple(result.values())).tolist()))
