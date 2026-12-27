"""Executable regression cases shared by the numbered audits and randomized tests."""

from types import SimpleNamespace

import torch

from ura.bench.evaluation import Evaluation
from ura.interfaces import WAVState
from ura.model import WAVConfig, WAVTransformer
from ura.reference import Reference
from ura.train.pretrain_wav import GPURingBuffer, _actor_windows


def states(ids):
    vec = torch.zeros(len(ids), 75)
    vec[:, 0] = ids
    vec[:, 65] = 1
    return WAVState.unpack_vector(vec)


def feed(ring, tick, done):
    marker = torch.arange(ring.num_envs) * 10000 + tick
    state = states(marker)
    action = state.q
    ring.add_step(
        state,
        state.proprio_obs(),
        state.base_state_token(1.0),
        action,
        action,
        marker[:, None].float(),
        marker,
        torch.tensor(done),
    )


def check_rotation(capacity=7, width=2, new_width=2, resample=True):
    ring = GPURingBuffer(capacity, width, 1, "cpu")
    for tick in range(capacity + 2):
        feed(ring, tick, [False] * width)
    events = []
    env = SimpleNamespace(
        num_envs=new_width,
        resample_nominal_spec=lambda: events.append("sample"),
        reset_all=lambda: events.append("reset"),
    )
    ring = ring.rotate(env, resample)
    assert events == (["sample", "reset"] if resample else [])
    assert ring.num_envs == new_width and ring.size == ring.ptr == 0
    assert ring.sample_windows(1, horizon=1) is None
    for tick in (500, 501):
        feed(ring, tick, [False] * new_width)
    batch = ring.sample_windows(32, hist_len=5, horizon=1)
    assert (batch["frame_idx"] % 10000 == torch.tensor([500] * 5 + [501])).all()
    assert (batch["xi"].squeeze(1) == batch["frame_idx"][:, 4]).all()


def check_actor_iterations(steps=3):
    wav = WAVTransformer(WAVConfig(d_model=32, d_ff=64, n_layers=1, value_hidden=32))
    groups = [
        set(f())
        for f in (
            wav.action_parameters,
            wav.context_parameters,
            wav.world_model_parameters,
            wav.value_parameters,
            wav.aux_sysid_parameters,
        )
    ]
    assert sum(map(len, groups)) == len(set.union(*groups)) == len(list(wav.parameters()))
    ring = GPURingBuffer(4, 1, 1, "cpu")
    for tick in range(2):
        feed(ring, tick, [False])
    cfg = SimpleNamespace(imag_steps_per_iter=steps, imag_batch_size=2)
    count = 0
    for batch in _actor_windows(wav, ring, cfg, 1):
        count += 1
        assert {p for p in wav.parameters() if p.requires_grad} == groups[0]
        wav.zero_grad(set_to_none=True)
        obs = torch.cat((batch["obs"], batch["a_prev"]), -1)[:, 40:50]
        out = wav.forward_actor(torch.ones(2, 722), obs, torch.randn(2, 6, 158))
        out.square().mean().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in groups[0])
        assert all(p.grad is None for p in set.union(*groups[1:]))
        wav.set_role_trainable(False, False, False, True, False)
        assert {p for p in wav.parameters() if p.requires_grad} == groups[3]
    assert count == steps


def check_eval_lengths(lengths=(2, 7, 13), falls=(0, 3, 99)):
    trace = Evaluation([str(i) for i in range(len(lengths))], lengths, "cpu")
    limits = torch.tensor(lengths) - 1
    stop = torch.tensor(falls)
    for t in range(trace.max_steps):
        if trace.record((), stop == t):
            break
    alive = torch.stack([row[-1] for row in trace.snapshots])
    expected = torch.minimum(limits, stop + 1)
    assert len(alive) == int(expected.max())
    assert torch.equal(alive.sum(0), expected)
    assert torch.equal(trace.fell, stop < limits)
    assert torch.equal(alive, torch.arange(len(alive))[:, None] < expected)


def check_reference(lengths=(5, 2, 9), shift_xy=(3, -4), distance=1):
    ends = torch.tensor(lengths).cumsum(0) - 1
    n = sum(lengths)
    pos = torch.arange(n).float()[:, None, None].expand(-1, 14, 3).clone()
    ident = torch.eye(3).expand(n, 14, 3, 3)
    q = torch.arange(n).float()[:, None].expand(-1, 31)
    quat = torch.tensor([1.0, 0, 0, 0]).expand(n, 14, 4)
    ref = Reference(pos[:, 0], pos, ident, quat, pos, pos, q, ends)
    morph = SimpleNamespace(length_scale=1.0, slot_mask=torch.ones(31))
    start = ends - torch.minimum(torch.tensor(lengths) - 1, torch.tensor(distance))
    state = states(start)
    state.root_pos.copy_(pos[start, 0])
    state.root_pos[:, :2] += torch.tensor(shift_xy)
    shift = ref.anchor(start, state)
    assert not shift.requires_grad
    assert (shift[:, 0] == torch.tensor([*shift_xy, 0])).all()
    for frame in (start, ends):
        window = ref.window(frame, ends, state, morph, shift, deterministic=True)
        relative = window[..., :42].reshape(len(frame), 6, 14, 3)
        offsets = (window[..., -1] * 33).round().long()
        # Independent oracle with scalar inclusive ends, never index the next clip.
        expected = torch.tensor(
            [[min(f + d, e) for d in ds] for f, e, ds in zip(frame.tolist(), ends.tolist(), offsets.tolist())]
        )
        assert (window[..., -32:-1] == expected[..., None]).all()
        targets = ref.targets(expected.T, shift)[0].transpose(0, 1)
        torch.testing.assert_close(relative, targets - state.root_pos[:, None, None], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(targets, pos[expected] + shift[:, None])


class ScriptedZoo:
    """Each state identifies a lane, a reset generation and an age within its episode."""

    device = "cpu"
    morph = SimpleNamespace(length_scale=1.0, slot_mask=torch.ones(31), kappa=torch.ones(722))
    num_clips = 1

    def __init__(self, periods):
        self.num_envs = len(periods)
        self.periods = torch.tensor(periods)
        self.clip_id_of_frame = torch.zeros(max(periods) + 1, dtype=torch.long)
        self.generation = 100000 * torch.arange(self.num_envs)
        self.f = torch.zeros(self.num_envs, dtype=torch.long)
        self.resets = torch.zeros_like(self.f)
        self.ticks = 0

    def reset_all(self):
        self.f.zero_()

    def reset_envs(self, ids):
        assert (self.f[ids] == self.periods[ids]).all()
        self.resets[ids] += 1
        self.generation[ids] += 100
        self.f[ids] = 0

    def get_wav_state(self):
        return states(self.generation + self.f)

    def get_pd_ref_action_canonical(self, noise_std):
        return self.get_wav_state().q + 1.0

    def step_canonical(self, action):
        assert (self.f < self.periods).all(), "a terminated lane was stepped without reset"
        self.f += 1
        self.ticks += 1
        return dict(
            state=self.get_wav_state(),
            f=self.f.clone(),
            clip_id=self.clip_id_of_frame[self.f],
            done=self.f == self.periods,
        )


def check_unseen_reset(periods=(1, 4, 3), budget=29):
    from scripts.run_unseen_wm_eval import collect_zoo_buf

    env = ScriptedZoo(periods)
    buf = collect_zoo_buf(env, budget, noise_std=0)
    assert buf.transition_count == budget
    assert buf.total_steps == budget + len(buf.episodes)
    assert (env.resets == env.ticks // env.periods).all()
    for ep in buf.episodes:
        x = ep["state_vec"][:, 0]
        assert (x.diff() == 1).all() and len(x) >= 2
        assert (x[0] % 100) == 0 and ep["frame_idx"][0] == 0
        assert torch.equal(ep["frame_idx"], x.long() % 100)
        assert torch.equal(ep["action"][:-1, 0], x[1:])
        assert ep["a_prev"][0].count_nonzero() == 0
        assert torch.equal(ep["a_prev"][1:], ep["action"][:-1])
        assert ep["action"][-1].count_nonzero() == 0
    return buf
