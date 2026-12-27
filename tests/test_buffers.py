"""Properties of streaming storage, sampling, termination and integer budgets."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hypothesis import given, strategies as st

from regression_cases import check_unseen_reset, feed, states
from ura.adapt import ura_adapt
from ura.adapt.collection import ActorHistory, EpisodeWriter
from ura.adapt.ura_adapt import TargetEpisodeBuffer
from ura.bench.collector import collect_blackbox_rollouts, rollout_plan
from ura.bench.mismatch_env import BlackBoxTargetEnv
from ura.interfaces import WAVState, compute_state_delta
from ura.train.pretrain_wav import GPURingBuffer


@given(st.lists(st.booleans(), min_size=1, max_size=16), st.integers(1, 100))
def test_budget_cuts_close_episodes_without_resetting_live_lanes(done, budget):
    env = SimpleNamespace(num_envs=len(done), device="cpu", morph=SimpleNamespace(length_scale=1.0))
    buf = TargetEpisodeBuffer("cpu")
    writer = EpisodeWriter(buf, env, budget)
    flags = torch.tensor(done)
    ids = torch.arange(len(done))
    while writer.remaining > 0:
        frame = ids * 1000 + writer.tick
        writer.record(states(frame), torch.ones(len(done), 31), frame, ids)
        reset = writer.finish(flags, states(frame + 1), frame + 1, ids)
        assert torch.equal(reset, flags.nonzero().flatten())
    assert sum(len(ep["obs"]) - 1 for ep in buf.episodes) == budget
    for ep in buf.episodes:
        assert (ep["frame_idx"].diff() == 1).all()
        assert (ep["clip_id"] == ep["clip_id"][0]).all()


@given(st.sampled_from(["clean", "low", "high"]), st.integers(1, 16))
def test_evaluation_pose_owns_snapshot_and_excludes_estimator_drift(mode, width):
    frame = torch.arange(width)
    state = states(frame)
    state.root_pos[:, 0] = 1.0 if mode == "clean" else 2.0
    clean = state.clone()
    clean.root_pos[:, 0] = 1.0
    reference = (clean.root_pos, clean.root_quat, clean.q, frame.clone())
    env = SimpleNamespace(_estimator_mode=mode, eval_mocap_state=lambda: reference)
    out = SimpleNamespace(wav_state_est=state, frame_idx=frame)
    pose = BlackBoxTargetEnv.evaluation_pose(env, out)
    for x in (state.root_pos, state.root_quat, state.q, frame):
        x.add_(5)
    torch.testing.assert_close(pose, reference, rtol=0, atol=0)


@given(st.integers(1, 32), st.integers(1, 12))
def test_short_diagnostics_preserve_training_rng_and_valid_horizons(length, short):
    buf = check_unseen_reset([length], length)
    long = max(length, short) + 1
    before = torch.get_rng_state()
    with patch.object(ura_adapt, "open_loop", lambda _, batch, *args: batch["state_fut"]):
        result = ura_adapt._eval_target_wm_nse(None, buf, None, torch.ones(31), 1, (short, long), 4)
    assert torch.equal(before, torch.get_rng_state())
    assert result[f"target_nse_{long}"] is None
    assert result[f"target_nse_{short}"] == (0.0 if short <= length else None)
    assert ura_adapt._metric_text(result, f"target_nse_{long}") == "n/a"
    json.dumps(ura_adapt._wm_report(result), allow_nan=False)


@given(st.integers(1, 120000), st.integers(1, 64), st.integers(1, 192))
def test_rounds_never_execute_an_extra_physics_step(total, rounds, limit):
    if total < rounds:
        with pytest.raises(ValueError):
            rollout_plan(total, rounds, limit)
        return
    width, budgets = rollout_plan(total, rounds, limit)
    assert 1 <= width <= limit and len(budgets) == rounds
    assert min(budgets) >= width and max(budgets) - min(budgets) <= width
    assert sum(budgets) == total and all(b % width == 0 for b in budgets)


@given(st.integers(2, 18), st.integers(1, 6), st.integers(1, 16), st.lists(st.booleans(), min_size=2, max_size=50))
def test_ring_matches_chronological_oracle(capacity, horizon, hist, resets):
    buf = GPURingBuffer(capacity, 1, 1, "cpu")
    for t, reset in enumerate(resets):
        feed(buf, t, [reset])
    retained = max(0, len(resets) - capacity)
    valid = set()
    start = retained
    for end in range(retained, len(resets)):
        if end - start >= horizon:
            valid.add(tuple(max(start, t) for t in range(end - horizon - hist + 1, end + 1)))
        if resets[end]:
            start = end + 1
    window = buf.sample_windows(65, hist, horizon)
    if not valid:
        assert window is None
        return
    frames = window["frame_idx"]
    assert all(tuple(row) in valid for row in frames.tolist())
    assert torch.equal(frames, window["state_vec"][..., 0])
    assert torch.equal(window["xi"][:, 0], frames[:, hist - 1])


@given(st.integers(1, 12), st.integers(1, 30))
def test_exact_horizon_and_cache_invalidation(horizon, hist):
    buf = TargetEpisodeBuffer("cpu")
    assert buf.sample_wm_windows(1, horizon) is None
    for first in (0, 1000):
        ids = torch.arange(horizon + 1) + first
        state = states(ids)
        action = state.q.clone()
        buf.add_episode(
            state.pack_vector(),
            state.proprio_obs(),
            state.base_state_token(1),
            action.roll(1, 0),
            action,
            torch.zeros(len(ids), 87),
            ids,
            torch.zeros_like(ids),
        )
        window = buf.sample_wm_windows(128, horizon, hist)
        assert window is not None
        anchor = window["state_0"][:, 0]
        assert (anchor % 1000 == 0).all() and anchor.max() == first
        assert (window["obs_hist"][..., 0] == anchor[:, None]).all()
        assert (window["state_fut"][..., 0] == anchor[:, None] + torch.arange(1, horizon + 1)).all()
        assert (window["action_fut"][..., 0] + 1 == window["state_fut"][..., 0]).all()


@given(st.integers(2, 18), st.integers(0, 7), st.booleans())
def test_buffer_owns_snapshots_when_a_logger_reuses_its_inputs(n, column, packed):
    buf = TargetEpisodeBuffer("cpu")
    frames = torch.arange(n)
    x = states(frames)
    fields = dict(
        state_vec=x.pack_vector(), obs=x.proprio_obs(), base_state=x.base_state_token(1),
        a_prev=x.q.clone(), action=x.q.clone(), pm_obs=torch.zeros(n, 87), frame_idx=frames, clip_id=torch.zeros_like(frames),
    )
    key = list(fields)[column]
    expected = fields[key].clone()
    buf.add_episode(*fields.values())
    if packed:
        buf.sample_wm_windows(1, n - 1)
    fields[key].fill_(-20)
    buf.add_episode(*fields.values())
    assert torch.equal(buf.episodes[0][key], expected)
    assert torch.equal(buf._pack()[key][:n], expected)


@given(st.lists(st.integers(1, 12), min_size=1, max_size=4), st.integers(2, 85))
def test_stats_match_independent_episodes(periods, budget):
    buf = check_unseen_reset(periods, budget)
    mask = torch.ones(31)
    data = [ep["state_vec"] for ep in buf.episodes]
    deltas = torch.cat(
        [compute_state_delta(WAVState.unpack_vector(s[:-1]), WAVState.unpack_vector(s[1:]), mask) for s in data]
    )
    mu, sigma = buf.compute_delta_stats(mask)
    torch.testing.assert_close(mu, deltas.mean(0))
    torch.testing.assert_close(sigma, deltas.std(dim=0, correction=0).clamp_min(0.02))
    sample = buf.sample_imag_starts(20)
    assert torch.equal(sample["state_0"][:, 0], sample["obs_hist"][:, -1, 0])
    assert (sample["obs_hist"][..., 0].diff(dim=1).abs() <= 1).all()


@given(st.lists(st.booleans(), min_size=1, max_size=16))
def test_reset_only_changes_selected_history_lanes(done):
    obs = torch.arange(len(done) * 68).view(-1, 68).float()
    action = torch.ones(len(done), 31)
    mask = torch.tensor(done)
    history = ActorHistory(obs)
    history.update(obs + 1, action, mask.nonzero().flatten())
    assert (history.obs[mask] == obs[mask, None] + 1).all()
    assert not history.actions[mask].any()
    assert (history.obs[~mask, :-1] == obs[~mask, None]).all()
    assert (history.actions[~mask, -1] == action[~mask]).all()


class BlackBox:
    device = "cpu"
    profile_name = "test"
    _estimator_mode = "clean"

    def __init__(self, periods):
        self.num_clips = self.num_envs = len(periods)
        self.periods = torch.tensor(periods)
        self.clips = [SimpleNamespace(clip_id=str(i)) for i in range(len(periods))]
        self.morph = SimpleNamespace(name="test", action_scale_native=torch.ones(25), native_to_slot=list(range(25)))
        self.age = torch.zeros(len(periods), dtype=torch.long)
        self.labels = torch.arange(len(periods))
        self.n = 0

    def output(self):
        state = states(self.age)
        return SimpleNamespace(
            wav_state_est=state,
            pm_obs=state.q[:, :1],
            pm_goal=state.q[:, :1],
            clip_id=self.labels.clone(),
            frame_idx=self.age.clone(),
            obs_proprio=state.proprio_obs(),
            done=self.age >= self.periods,
            fell=self.age >= self.periods,
        )

    def reset(self, clip_indices, start_offsets, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.age[ids] = 0
        self.labels[ids] = clip_indices
        return self.output()

    def step(self, action, action_space):
        assert action_space == "pm_raw" and (self.age < self.periods).all()
        self.n += self.num_envs
        self.age += 1
        return self.output()


@given(st.lists(st.integers(1, 12), min_size=1, max_size=5), st.integers(1, 100))
def test_blackbox_stable_order_and_no_cpu_alias(periods, budget):
    env = BlackBox(periods)
    data = collect_blackbox_rollouts(env, lambda obs, goal: (goal + 1).expand(-1, 25), budget_minutes=budget / 3000)
    ep, frame = data["episode_id"], data["frame_idx"]
    assert budget <= env.n < budget + len(periods)
    assert data["meta"]["executed_lane_steps"] == env.n
    assert len(ep) == budget and (ep.diff() >= 0).all()
    assert (frame == data["state_est"][:, 0]).all()
    assert (data["next_state_est"][:, 0] == frame + 1).all()
    assert (data["a_t"][:, 0] == frame + 1).all()
    assert (data["a_prev"][:, 0] == frame).all()
    assert (data["pm_obs_hist"][:, -1, 0] == frame).all()
    assert (ep.diff() != 0).equal(frame[1:] == 0)
    assert (frame.diff()[ep.diff() == 0] == 1).all()
