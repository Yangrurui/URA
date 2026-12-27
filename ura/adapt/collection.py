"""Record privilege-free transitions, including the final state of truncated episodes."""

from __future__ import annotations

import torch

from ura.interfaces import WAVState
from ura.reference import ActorHistory as ActorHistory


class EpisodeWriter:
    """Store time-major batches on device, splitting only on termination or budget cuts."""

    def __init__(self, buf, env, budget):
        self.buf = buf
        self.scale = env.morph.length_scale
        self.width = env.num_envs
        self.remaining = budget
        self.tick = 0
        self.first = [0] * self.width
        self.lanes = torch.arange(self.width, device=env.device)
        self.columns = None

    def record(self, state, action, frame, clip, pm_obs=None):
        batch = (state.pack_vector(), action, frame, clip)
        if pm_obs is not None:
            batch += (pm_obs,)
        if self.columns is None:
            ticks = (self.remaining + self.width - 1) // self.width
            self.columns = [x.new_empty((ticks, *x.shape)) for x in batch]
        for column, x in zip(self.columns, batch):
            column[self.tick].copy_(x)
        self.tick += 1

    def finish(self, done, state, frame, clip, pm_obs=None):
        """Append post-step states before reset. A budget cut never requests a reset."""
        resets = done.nonzero().flatten()
        active = min(self.remaining, self.width)
        self.remaining -= active
        ids = resets
        if self.remaining < self.width:
            closing = (self.lanes < active) & (done | (self.lanes >= self.remaining))
            ids = closing.nonzero().flatten()
        if not len(ids):
            return resets
        tail = (state.pack_vector(), None, frame, clip, pm_obs)
        for i in ids.tolist():
            span = slice(self.first[i], self.tick)
            self.first[i] = self.tick
            rows = []
            for column, final in zip(self.columns, tail):
                last = torch.zeros_like(column[0, i]) if final is None else final[i]
                rows.append(torch.cat((column[span, i], last[None])))
            vec, actions, frames, clips = rows[:4]
            states = WAVState.unpack_vector(vec)
            pm = rows[4] if pm_obs is not None else vec.new_zeros((len(vec), 87))
            self.buf.add_episode(
                vec,
                states.proprio_obs(),
                states.base_state_token(self.scale),
                actions.roll(1, 0),
                actions,
                pm,
                frames,
                clips,
            )
        return resets


@torch.no_grad()
def collect_zoo(env, buf, budget, noise, wav=None, pd_mix=0.0, bf16=True):
    """Use a PD reference or a WAV policy on the same reset-safe collection path."""
    n, dev = env.num_envs, env.device
    writer = EpisodeWriter(buf, env, budget)
    lanes = writer.lanes
    if wav is None:
        env.reset_all()
    else:
        wav.eval()
        env.reset_to_clips(lanes, lanes % env.num_clips, start_offsets=torch.randint(150, (n,), device=dev))
    state = env.get_wav_state()
    history = ActorHistory(state.proprio_obs())
    n_pd = int(round(n * pd_mix))
    while writer.remaining > 0:
        frame = env.f
        clip = env.clip_id_of_frame[frame]
        if wav is None:
            action = env.get_pd_ref_action_canonical(noise_std=noise)
        else:
            action = history.predict(wav, env.reference, frame, clip, state, env.morph, bf16)
            if n_pd > 0:
                action[:n_pd] = env.get_pd_ref_action_canonical(noise_std=0)[:n_pd]
            if noise > 0:
                action = action + torch.randn_like(action) * noise
            action = action * env.morph.slot_mask
        writer.record(state, action, frame, clip)
        out = env.step_canonical(action)
        state = out["state"]
        ids = writer.finish(out["done"], state, out["f"], out["clip_id"])
        if len(ids):
            if wav is None:
                env.reset_envs(ids)
            else:
                clips = torch.randint(env.num_clips, (len(ids),), device=dev)
                env.reset_to_clips(ids, clips, start_offsets=torch.randint(250, (len(ids),), device=dev))
            state = env.get_wav_state()
        if wav is not None:
            history.update(state.proprio_obs(), action, ids)
    return budget
