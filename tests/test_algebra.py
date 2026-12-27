"""Numerical differential tests for the algebraic obligations in verification/."""

import math
from types import SimpleNamespace

import pytest
import torch
from hypothesis import given, strategies as st

from ura import reference
from ura.bench.baselines import _ppo_reference, generalized_advantage
from ura.bench.metrics import compute_episode_metrics
from ura.bench.mismatch_env import BlackBoxTargetEnv, command_age
from ura.interfaces import (
    WAVState,
    build_history_tokens,
    canonical_action_to_native,
    compute_state_delta,
    integrate_state,
    native_action_to_canonical,
    quat_normalize,
    quat_to_mat,
    yaw_mat,
)
from ura.model.rewards import compute_imagined_return, compute_td_lambda_targets
from ura.model.wav_transformer import extract_history_slices
from ura.train.pretrain_envs import get_excluded_eval_filenames
from ura.zoo.retarget import _adam_paths, _finite_diff_per_clip


seeds = st.integers(0, 2**31 - 1)
unit = st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)


@given(seeds, st.integers(1, 11))
def test_history_order_and_offsets(seed, size):
    tokens = torch.randn(size, 50, 99, generator=torch.Generator().manual_seed(seed))
    old, recent, earlier, later = build_history_tokens(tokens[..., :68], tokens[..., 68:])
    assert torch.equal(old, tokens[:, earlier + 49])
    assert torch.equal(recent, tokens[:, later + 49])
    assert torch.equal(earlier, torch.arange(-49, -9, 5))
    assert torch.equal(later, torch.arange(-9, 1))
    torch.testing.assert_close(extract_history_slices(tokens), (old, recent), atol=0, rtol=0)


@given(seeds, st.integers(1, 31))
def test_injective_action_mapping_and_adjoint(seed, n):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randperm(31, generator=g)[:n]
    scales = 0.01 + torch.rand(n, generator=g, dtype=torch.double)
    x = torch.randn(2, 4, n, generator=g, dtype=torch.double, requires_grad=True)
    packed = native_action_to_canonical(x, scales, ids)
    assert packed.index_select(-1, ids).equal(x * scales)
    assert packed.count_nonzero() == x.count_nonzero()
    y = canonical_action_to_native(packed, scales, ids)
    torch.testing.assert_close(y, x)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.ones_like(x))


@given(seeds)
def test_state_delta_roundtrip_on_active_slots(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(8, 75, generator=g, dtype=torch.double)
    mask = (torch.rand(31, generator=g) > 0.25).double()
    state = WAVState.unpack_vector(x.clone())
    assert state.pack_vector().equal(x)
    state.root_quat = quat_normalize(state.root_quat)
    state.q *= mask
    state.qd *= mask
    delta = torch.randn(8, 74, generator=g, dtype=torch.double) * 0.03
    delta[:, :62] *= mask.repeat(2)
    s1 = integrate_state(state, delta, mask)
    torch.testing.assert_close(s1.root_quat.norm(dim=-1), torch.ones(8, dtype=torch.double))
    # Heading normalization uses epsilon. Its transpose is only an approximate inverse.
    torch.testing.assert_close(compute_state_delta(state, s1, mask), delta, atol=5e-6, rtol=1e-5)
    torch.testing.assert_close(quat_to_mat(s1.root_quat), quat_to_mat(-s1.root_quat))


@given(seeds, st.integers(1, 100))
def test_advantage_preserves_original_rounding(seed, n):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(seed)
    r, v = torch.randn(2, n, generator=gen)
    ids = (torch.rand(n, generator=gen) < .1).long().cumsum(0)
    done = torch.rand(n, generator=gen) < .1
    result = torch.empty_like(v)
    for i in reversed(range(n)):
        connected = i + 1 < n and ids[i + 1] == ids[i] and not done[i]
        delta = r[i] + .99 * (v[i + 1] if connected else 0.) - v[i]
        result[i] = delta + (.99 * .95 * result[i + 1] if connected else 0.)
    actual = generalized_advantage(r.to(device), v.to(device), ids.to(device), done.to(device), .99, .95)
    torch.testing.assert_close(tuple(x.cpu() for x in actual), (result, result + v), atol=0, rtol=0)
    with pytest.raises(ValueError):
        generalized_advantage(r, v, ids, done[:-1], .99, .95)


@given(st.integers(2, 64))
def test_ppo_reference_recomputes_all_reward_fields_in_one_batch(n):
    keys = ("root_pos", "root_quat", "root_lin_vel_w", "root_ang_vel_w", "q_slot", "qd_slot")
    fields = ("body_pos_w", "body_rot_w", "body_lin_vel_w", "body_ang_vel_w")
    ref = {key: torch.arange(n * 2)[::2] + i for i, key in enumerate(keys)}
    ref.update(dict.fromkeys(fields))

    def forward(*args):
        assert all(a.is_contiguous() and torch.equal(a, ref[k]) for k, a in zip(keys, args, strict=True))
        return 1, None, 2, 3, 4

    env = SimpleNamespace(fk=SimpleNamespace(forward_with_vel=forward), get_reference_frames=lambda ix: ref.copy())
    result = _ppo_reference(env, torch.arange(n))
    assert [result[key] for key in fields] == [1, 2, 3, 4]


@given(seeds, st.integers(1, 129), unit, unit)
def test_advantage_scan_matches_scalar_recurrence(seed, n, gamma, lam):
    g = torch.Generator().manual_seed(seed)
    r, v = torch.randn(2, n, generator=g, dtype=torch.double)
    ids = (torch.rand(n, generator=g) < 0.1).long().cumsum(0)
    done = torch.rand(n, generator=g) < 0.05
    result = torch.zeros_like(v)
    for i in reversed(range(n)):
        cont = i + 1 < n and ids[i] == ids[i + 1] and not done[i]
        result[i] = r[i] - v[i]
        if cont:
            result[i] += gamma * (v[i + 1] + lam * result[i + 1])
    torch.testing.assert_close(generalized_advantage(r, v, ids, done, gamma, lam), (result, result + v))


@given(seeds, st.integers(1, 35), unit, unit)
def test_first_clip_end_and_td_lambda(seed, n, gamma, lam):
    g = torch.Generator().manual_seed(seed)
    r = torch.randn(n, 4, generator=g, dtype=torch.double).requires_grad_()
    v = torch.randn(n + 1, 4, generator=g, dtype=torch.double).requires_grad_()
    d = torch.rand(n, 4, generator=g, dtype=torch.double)
    d[n // 2, 0] = 1
    cut = torch.rand(n, 4, generator=g) < 0.12
    cut[:, 0] = False
    ans, cont, final = compute_imagined_return(r, d, v[-1], gamma, cut, v[1:])
    td = compute_td_lambda_targets(r, d, v[:-1], v[-1], gamma, lam)
    assert not td.requires_grad
    future = target = v[-1].detach()
    for i in reversed(range(n)):
        future = r[i] + gamma * (1 - d[i]) * torch.where(cut[i], v[i + 1], future)
        target = r[i] + gamma * (1 - d[i]) * ((1 - lam) * v[i + 1] + lam * target)
        torch.testing.assert_close(target, td[i])
    torch.testing.assert_close(ans, future)
    (gradient,) = torch.autograd.grad(ans.sum(), r)
    torch.testing.assert_close(gradient, cont * (gamma ** torch.arange(n, dtype=r.dtype))[:, None])
    assert (final[cut.any(0)] == 0).all()


@given(st.integers(0, 12), st.integers(0, 3), st.floats(0, 0.2), seeds)
def test_delay_and_backlash_model(delay, sub, dz, seed):
    assert command_age(delay, sub, 4) == -((sub - delay) // 4)
    g = torch.Generator().manual_seed(seed)
    previous, target = torch.randn(2, 3, 25, generator=g)
    env = BlackBoxTargetEnv.__new__(BlackBoxTargetEnv)
    env._backlash_state = previous
    from types import SimpleNamespace

    env._profile = SimpleNamespace(backlash_rad=dz)
    y = env._apply_backlash(target)
    torch.testing.assert_close(y, torch.clamp(previous, target - dz, target + dz), atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(env._apply_backlash(target), y)


@given(st.lists(st.integers(1, 25), min_size=1, max_size=8), st.integers(0, 4), seeds)
def test_per_clip_velocity_never_crosses_gaps(lengths, gap, seed):
    limits = torch.tensor(lengths) + gap
    starts = limits.cumsum(0) - limits
    ends = starts + torch.tensor(lengths) - 1
    x = torch.randn(int(limits.sum()), 3, generator=torch.Generator().manual_seed(seed))
    expected = torch.zeros_like(x)
    for s, e in zip(starts.tolist(), ends.tolist()):
        if s != e:
            expected[s:e] = (x[s + 1 : e + 1] - x[s:e]) / 0.02
            expected[e] = expected[e - 1]
    assert torch.equal(expected, _finite_diff_per_clip(x, starts, ends, 0.02))


@given(st.integers(1, 20), st.booleans())
def test_explicit_training_paths_exclude_holdout(count, reverse):
    excluded = sorted(get_excluded_eval_filenames())
    paths = ["training.npz", *excluded[:count]]
    if reverse:
        paths.reverse()
    assert _adam_paths(paths, ".", set(excluded), 1, 42) == ["training.npz"]
    assert _adam_paths(paths, ".", set(), 1, 42) == paths
    with pytest.raises(ValueError, match="No Adam training"):
        _adam_paths(excluded, ".", set(excluded), 1, 42)


def test_renamed_symlinks_and_explicit_paths_cannot_reintroduce_eval_clips(tmp_path):
    from ura.zoo.retarget import load_and_retarget_adam_clips

    source = tmp_path / next(iter(get_excluded_eval_filenames()))
    source.touch()
    alias = tmp_path / "training.npz"
    alias.symlink_to(source)
    for paths in (None, [alias], [source]):
        with pytest.raises(ValueError, match="No Adam training"):
            load_and_retarget_adam_clips("adam_v2", paths, clips_root=str(tmp_path))


@given(st.integers(1, 100), st.integers(-20, 20), st.booleans())
def test_local_global_scores_and_no_invented_alive_samples(n, dx, fell):
    reference = torch.zeros(n, 14, 3)
    robot = reference.clone()
    robot[..., 0] += 12 + torch.arange(n)[:, None] * dx * 0.01
    quat = torch.tensor([1.0, 0, 0, 0]).expand(n, -1)
    q = torch.zeros(n, 31)
    alive = torch.ones(n, dtype=torch.bool)
    args = "clip", "suite", robot, reference, quat, quat, q, q, alive, fell
    m = compute_episode_metrics(*args)
    assert m.mpjpe_cm == 0 and m.alive_steps == n
    assert m.success == (not fell and m.max_global_err_m <= 0.5)
    assert math.isclose(m.g_mpjpe_cm, abs(dx) * (n - 1) / 2, abs_tol=2e-4)
    alive.zero_()
    with pytest.raises(ValueError, match="alive"):
        compute_episode_metrics(*args)
    assert not alive.any()


@given(st.integers(0, 1000), st.integers(2, 80), st.integers(-(2**63), 2**63 - 1))
def test_reset_cannot_cross_into_a_neighbour(start, length, offset):
    starts = torch.tensor([start, start + length])
    ends = starts + torch.tensor([length - 1, 1])
    offsets = torch.tensor([offset, offset])
    actual = reference.initial_frames(starts, ends, offsets)
    assert actual.tolist() == [start + min(max(0, offset), max(0, length - 3)), start + length]
    assert torch.all((starts <= actual) & (actual < ends))
    assert torch.equal(reference.initial_frames(starts, ends, None), starts)


@given(st.integers(1, 40), st.integers(0, 40), st.integers(1, 5))
def test_valid_score_requires_one_alive_prefix_and_active_joints(n, tail, gap):
    pos = torch.zeros(n + gap + tail, 14, 3)
    quat = torch.tensor([1.0, 0, 0, 0]).expand(len(pos), -1)
    q = torch.zeros(len(pos), 31)
    args = "clip", "suite", pos, pos, quat, quat, q, q
    alive = torch.arange(len(pos)) < n
    score = compute_episode_metrics(*args, alive, False, clip_total_steps=n)
    assert score.success and score.completion == 1
    with pytest.raises(ValueError, match="active joint"):
        compute_episode_metrics(*args, alive, False, slot_mask=torch.zeros(31))
    alive[n - 1], alive[n - 1 + gap] = False, True
    with pytest.raises(ValueError, match="alive"):
        compute_episode_metrics(*args, alive, False, clip_total_steps=n)


def test_stronger_floating_point_claims_have_counterexamples():
    assert torch.isnan(torch.tensor(float("nan")) * 0)
    ident = torch.eye(3, dtype=torch.float64)
    h = yaw_mat(ident)
    assert not torch.equal(h.T @ h, ident)
    assert command_age(16, 0, 4) == 3  # The historical interface saturates beyond three ticks.
