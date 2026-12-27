"""Integration properties for the policy, value bootstrap, calibration and CUDA replay."""

import gc
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hypothesis import given, settings, strategies as st

from ura.adapt import ura_adapt
from ura.adapt.ura_adapt import AdaptConfig, _imagination_policy_and_critic_update
from ura.interfaces import WAVState, history_groups
from ura.model import WAVConfig, WAVTransformer
from ura.graph import BackwardReplay, capture
from ura.model.imagination import _pm_targets, critic_loss, encode_pm_motion, imagine
from ura.model.rewards import RewardConfig
from ura.model.rollout import open_loop, prediction_loss
from ura.reference import Reference


def stationary(n):
    vectors = torch.zeros(n, 75)
    vectors[:, 65] = 1
    return WAVState.unpack_vector(vectors)


@settings(max_examples=24, deadline=None)
@given(st.integers(1, 20), st.integers(120, 145))
def test_history_adjoint_matches_recorded_indexing(width, exponent):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.zeros(width, 50, 99, device=device, requires_grad=True)
    actual = history_groups(x[..., :68], x[..., 68:])
    expected = tuple(x.index_select(1, torch.tensor(list(rows), device=device))
                     for rows in (range(0, 40, 5), range(40, 50)))
    weights = tuple(torch.full_like(t, 2.0 ** -exponent) for t in expected)
    reference, = torch.autograd.grad(expected, x, weights)
    measured, = torch.autograd.grad(actual, x, weights)
    assert torch.equal(measured, reference)


@given(st.integers(2, 8), st.integers(1, 15), st.booleans())
def test_value_update_batch_order(steps, width, pretraining):
    calls = []
    features = torch.arange(steps * width, dtype=torch.float32).view(steps, width)
    inputs = [(row,) for row in features]

    def predict(x):
        calls.append(x.clone())
        return x

    model = SimpleNamespace(forward_value=predict)
    loss = critic_loss(model, (inputs, features), pretraining=pretraining)
    assert loss.item() == 0
    assert [len(x) for x in calls] == ([steps * width] if pretraining else [width] * steps)
    assert torch.equal(torch.cat(calls), features.flatten())


@given(st.lists(st.integers(-10000, 10000), max_size=64))
def test_log_means_preserve_python_scalar_order(samples):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = torch.tensor(samples, dtype=torch.float32, device=device).unbind()
    assert ura_adapt._log_mean(values) == sum(samples) / max(1, len(samples))


@settings(max_examples=12)
@given(st.lists(st.integers(-3, 3), min_size=5, max_size=9), st.booleans())
def test_joint_backward_uses_pre_update_targets_and_preserves_each_loss(targets, use_value):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    actor = torch.nn.Parameter(torch.ones(1, device=device))
    head = torch.nn.Linear(1, 1, bias=False, device=device)
    torch.nn.init.zeros_(head.weight)
    values = torch.tensor(targets, device=device, dtype=torch.float32)[:, None]
    stream = iter(values)

    def roles(action, value, **kwargs):
        actor.requires_grad_(action)
        head.requires_grad_(value)

    def imagine_once(model, env, fk, batch, *args, motion=None):
        assert motion is None
        objective = -(actor - batch["target"]).square()
        critic = ([(torch.ones_like(actor),)], actor.detach().clone()[None]) if use_value else None
        return objective, actor.new_zeros(()), critic

    model = SimpleNamespace(action_parameters=lambda: [actor], value_parameters=head.parameters,
                            forward_value=head, value_head=head, set_role_trainable=roles)
    buf = SimpleNamespace(sample_imag_starts=lambda n: {"target": next(stream)})
    cfg = AdaptConfig(policy_type="ura_actor", mode="ura_cross" if use_value else "no_value",
                      policy_steps_per_round=len(targets), alpha_bc=0, grad_clip=100)
    a_opt = torch.optim.SGD([actor], lr=0.125)
    v_opt = torch.optim.SGD(head.parameters(), lr=0.125)
    with patch("ura.adapt.ura_adapt.imagine", imagine_once):
        log = _imagination_policy_and_critic_update(model, None, a_opt, v_opt, buf, None, None, cfg)
    a, v, losses = 1.0, 0.0, []
    for target in targets:
        if use_value:
            losses.append((v - a) ** 2)
            v += (a - v) / 4
        a += (target - a) / 4
    assert actor.item() == a and head.weight.item() == v
    assert log["val_loss"] == sum(torch.tensor(losses, dtype=torch.float32).tolist()) / len(targets)


class StaticMotion:
    """A zero-delta model makes an anchor mistake observable at any time, including T."""

    def __init__(self):
        self.queries = []

    def forward_actor(self, descriptors, history, window):
        self.queries.append(window)
        return history.new_zeros((len(history), 31))

    def encode_wm_context(self, descriptors, old, recent, base):
        return {"h_old_pooled": old[:, 0], "morph_summary": descriptors}

    def forward_wm_step(self, descriptors, old, recent, base, action):
        ctx = self.encode_wm_context(descriptors, old, recent, base)
        return dict(ctx, delta=action.new_zeros((len(action), 74)))

    def forward_value(self, old, current, base, window, summary):
        self.queries.append(window)
        return window[:, 0, 0]

    def forward_state_with_vel(self, state):
        poses = state.root_pos[:, None].expand(-1, 14, -1)
        oriented = state.root_quat[:, None].expand(-1, 14, -1)
        zeros = torch.zeros_like(poses)
        return poses, oriented, None, zeros, zeros


@given(st.integers(-10, 10), st.integers(-10, 10), st.integers(1, 6))
def test_actual_actor_critic_and_terminal_query_share_anchor(dx, dy, horizon):
    n = 2
    state = stationary(n)
    state.root_pos[:, :2] = torch.tensor([[dx, dy], [dy, -dx]])
    starts = dict(
        state_0=state.pack_vector(),
        frame_idx=torch.arange(n),
        clip_id=torch.arange(n),
        obs_hist=torch.zeros(n, 50, 68),
        act_hist=torch.zeros(n, 50, 31),
        a_prev_0=state.q,
    )
    pos = torch.zeros(n, 14, 3)
    ref = Reference(
        torch.zeros(n, 3),
        pos,
        torch.eye(3).expand(n, 14, 3, 3),
        state.root_quat[:, None].expand(n, 14, 4),
        pos,
        pos,
        state.q,
        torch.arange(n),
    )
    morph = SimpleNamespace(
        length_scale=1.0,
        slot_mask=torch.ones(31),
        kappa=torch.ones(722),
        q_lo_slot=-torch.ones(31),
        q_hi_slot=torch.ones(31),
    )
    env = SimpleNamespace(reference=ref, morph=morph)
    cfg = AdaptConfig(imag_horizon=horizon, imag_action_noise=0.0, use_bf16=False, device="cpu")
    model = StaticMotion()
    returns, _, critic = imagine(model, env, model, starts, cfg, RewardConfig())
    assert len(model.queries) == 2 * horizon + 1
    assert torch.stack(model.queries)[..., :42].count_nonzero() == 0
    assert torch.isfinite(returns).all() and (returns > 4).all()
    assert not critic[1].requires_grad


@settings(max_examples=16)
@given(st.integers(1, 6), st.integers(1, 5), st.integers(1, 2**31 - 1))
def test_open_loop_does_not_observe_future_labels_or_call_auxiliary_head(horizon, n, seed):
    torch.manual_seed(seed)
    wav = WAVTransformer(WAVConfig(d_model=32, d_ff=64, n_layers=1, value_hidden=32))
    state = stationary(n)
    batch = dict(
        state_0=state.pack_vector(),
        obs_hist=torch.randn(n, 50, 68),
        act_hist=torch.randn(n, 50, 31),
        state_fut=state.pack_vector()[:, None].expand(-1, horizon, -1),
        action_fut=torch.randn(n, horizon, 31),
    )
    args = (torch.ones(722), torch.ones(31), 1.0, False)
    calls = []
    with wav.aux_sysid_head.register_forward_hook(lambda *args: calls.append(1)):
        with torch.no_grad():
            expected = open_loop(wav, batch, *args)
            poisoned = dict(batch, state_fut=torch.full_like(batch["state_fut"], torch.nan))
            assert torch.equal(expected, open_loop(wav, poisoned, *args))
        loss, _, _ = prediction_loss(wav, batch, *args)
        loss.backward()
    assert torch.isfinite(loss) and not calls
    assert all(p.grad is None for p in wav.aux_sysid_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in wav.world_model_parameters())


@given(st.booleans(), st.booleans())
def test_graph_capture_defers_warp_finalizers_and_restores_gc(enabled, fail):
    restore = gc.enable if gc.isenabled() else gc.disable
    stream = SimpleNamespace(device=None)
    check = pytest.raises(RuntimeError, match="capture failed") if fail else nullcontext()
    try:
        (gc.enable if enabled else gc.disable)()
        with (
            patch("torch.cuda.device", return_value=nullcontext()),
            patch("torch.cuda.CUDAGraph"),
            patch("torch.cuda.graph", return_value=nullcontext()),
            check,
            capture(stream),
        ):
            assert not gc.isenabled()
            if fail:
                raise RuntimeError("capture failed")
        assert gc.isenabled() == enabled
    finally:
        restore()


def _first_cuda_backward(_rank):
    # Running eager first would initialize the worker and hide capture failures.
    replay = BackwardReplay(enabled=True)
    replay.warmup_steps = 0
    weight = torch.nn.Parameter(torch.eye(8, device="cuda"))
    before = torch.cuda.get_rng_state()

    def backward(batch):
        prediction = batch["x"] @ weight
        prediction.sum().backward()
        return prediction.detach()

    x = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8)
    for inputs in (x, x.flip(1), x + 1):
        weight.grad = None
        result = replay(backward, {"x": inputs}, [weight])
        assert replay.graph is not None and torch.equal(result, inputs)
        assert torch.equal(weight.grad, inputs.sum(0)[:, None].expand_as(weight))
        assert torch.equal(before, torch.cuda.get_rng_state())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA stream capture")
def test_first_backward_captures_without_eager_or_random_draws():
    torch.multiprocessing.spawn(_first_cuda_backward, nprocs=1)


def replay_updates(samples, enabled, warmup_steps=2):
    replay = BackwardReplay(enabled)
    replay.warmup_steps = warmup_steps
    weight = torch.nn.Parameter(samples[0].new_ones(samples.size(-1)))
    optimizer = torch.optim.AdamW([weight], lr=0.001)
    history = []

    def backward(batch):
        x = batch["x"]
        loss = ((x + torch.randn_like(x)) * weight).square().mean()
        loss.backward()
        return loss.detach()

    for sample in samples:
        optimizer.zero_grad(set_to_none=True)
        loss = replay(backward, {"x": sample}, [weight])
        optimizer.step()
        history.append(torch.cat((loss[None], weight.detach(), weight.grad)))
    return torch.stack(history), replay, backward, weight


@given(st.lists(st.integers(1, 64), min_size=1, max_size=6))
def test_cached_goal_encoding_keeps_batch_shape_and_clip_boundaries(lengths):
    n = sum(lengths)
    ref = SimpleNamespace(ends=torch.tensor(lengths).cumsum(0) - 1, joints=torch.zeros(n, 31))
    rows = torch.arange(n, dtype=torch.float32)
    points = rows[:, None].expand(-1, 3).clone()
    rotations = torch.eye(3).expand(n, -1, -1).clone()
    data = dict(root_pos=points, root_R=rotations, root_lin_vel_w=points, root_ang_vel_w=points,
                q_slot=rows[:, None].expand(-1, 31), qd_slot=ref.joints)
    env = SimpleNamespace(reference=ref, get_reference_frames=lambda frames: {k: v[frames] for k, v in data.items()})

    def encode(x):
        assert x.shape == (32, 65)
        return x[:, :3] + x[:, -28:-25]

    pi = SimpleNamespace(encode=encode, xattn=False)
    bridge = SimpleNamespace(pi=pi, pi_init=pi, native_to_slot=torch.arange(25))
    rot, goals, z = encode_pm_motion(env, bridge, 32)
    assert goals.shape == (n, 65)
    assert torch.equal(rot, rotations)
    for end, length in zip(ref.ends, lengths):
        clip = torch.arange(end - length + 1, end + 1)
        frames = torch.stack([clip, (clip + 1).clamp_max(end)])
        _, goal = _pm_targets(env, frames, bridge.native_to_slot)
        torch.testing.assert_close(goals[clip], goal[0], rtol=0, atol=0)
        assert (goals[end, :3] == 0).all()
    assert torch.equal(z, goals[:, :3] + goals[:, -28:-25])
    assert encode_pm_motion(env, bridge, 16) is None
    pi.xattn = True
    assert encode_pm_motion(env, bridge, 32) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA stream capture")
@pytest.mark.parametrize("warmup_steps", [0, 1, 2])
@settings(max_examples=6)
@given(width=st.integers(1, 8), count=st.integers(5, 12))
def test_graph_replay_has_fresh_inputs_gradients_and_randomness(warmup_steps, width, count):
    samples = torch.arange(count * width, device="cuda", dtype=torch.float).view(count, width)
    torch.cuda.manual_seed(19)
    expected, *_ = replay_updates(samples, False)
    after = torch.cuda.get_rng_state()
    torch.cuda.manual_seed(19)
    actual, replay, backward, weight = replay_updates(samples, True, warmup_steps)
    assert torch.equal(after, torch.cuda.get_rng_state())
    assert torch.equal(expected, actual)
    for batch in ({"x": samples}, {"x": samples[0].double()}, {"y": samples[0]}):
        with pytest.raises(ValueError):
            replay(backward, batch, [weight])
    with pytest.raises(ValueError):
        replay(backward, {"x": samples[0]}, [weight.clone()])
