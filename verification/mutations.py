"""Reintroduce one documented fault per generated property, entirely in memory."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from hypothesis import find, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import regression_cases as cases
import test_algebra as algebra
import test_buffers as storage
import test_history as tests
import test_inputs as inputs
import test_rollout as rollout
import test_structure as structure
from ura import reference
from ura.bench import metrics
from ura.model import WAVTransformer


def mutants():
    integer = st.integers
    small = integer(1, 6)
    yield from ppo_mutants()

    rounded = patch.object(rollout.ura_adapt, "_log_mean", lambda xs: torch.stack(xs).mean().item())
    samples = st.lists(integer(-4, 4), min_size=3, max_size=7)
    yield "log mean rounded twice", rounded, rollout.test_log_means_preserve_python_scalar_order, st.tuples(samples)

    def unclipped(start, end, offsets):
        return start.clone() if offsets is None else torch.minimum(start + offsets, end - 2)

    wrong_start = patch.object(reference, "initial_frames", unclipped)
    yield "negative reset", wrong_start, algebra.test_reset_cannot_cross_into_a_neighbour, st.tuples(small, integer(2, 8), small)
    count_only = patch.object(metrics, "_alive_prefix", lambda alive, limit: int(alive.sum()))
    yield "score after gap", count_only, algebra.test_valid_score_requires_one_alive_prefix_and_active_joints, st.tuples(small, small, small)
    ring = patch.object(cases.GPURingBuffer, "clear", lambda self: None)
    yield (
        "stale spec",
        ring,
        tests.test_rotation_discards_other_morphologies,
        st.tuples(integer(2, 8), small, small, st.just(True)),
    )

    set_role = WAVTransformer.set_role_trainable

    def only_first(self, *args, **kwargs):
        if kwargs.get("action") and getattr(self, "_already_set", False):
            return
        self._already_set = True
        set_role(self, *args, **kwargs)

    train = patch.object(WAVTransformer, "set_role_trainable", only_first)
    yield "actor frozen after critic", train, tests.test_every_actor_step_restores_gradients, st.tuples(integer(2, 6))

    def too_long(names, lengths, device):
        return evaluation(names, [x + 1 for x in lengths], device)

    evaluation = cases.Evaluation
    ragged = patch.object(cases, "Evaluation", too_long)
    clips = st.lists(st.tuples(integer(2, 8), integer(0, 9)), min_size=1, max_size=5)
    yield "one extra frame", ragged, tests.test_ragged_eval_counts_transitions_including_first_fall, st.tuples(clips)

    publish = inputs.harvest_commercial._validated_xml

    def early_write(path, spec):
        path.write_text(spec.to_xml())
        return publish(path, spec)

    rejected = st.tuples(st.booleans(), st.just("reject"))
    premature = patch.object(inputs.harvest_commercial, "_validated_xml", early_write)
    yield "failed XML published", premature, inputs.test_only_validated_xml_replaces_a_model, rejected

    def all_missing(*args):
        return {f"target_nse_{h}": float("nan") for h in args[5]}

    missing = patch.object(storage.ura_adapt, "_eval_target_wm_nse", all_missing)
    yield "short horizons lost", missing, storage.test_short_diagnostics_preserve_training_rng_and_valid_horizons, st.tuples(small, small)

    def global_end(frame, offsets, end):
        return torch.minimum(frame[:, None] + offsets, end.max())

    future = patch.object(reference, "future_indices", global_end)
    lengths = st.lists(small, min_size=2, max_size=6)
    yield "cross-clip reads", future, tests.test_reference_window_stays_in_clip, st.tuples(lengths, small)

    original = reference.Reference.window

    def unshifted(self, frame, end, state, morph, shift, **kwargs):
        return original(self, frame, end, state, morph, None, **kwargs)

    window = patch.object(reference.Reference, "window", unshifted)
    shift = st.tuples(integer(-3, 3), integer(-3, 3))
    yield "unanchored inputs", window, tests.test_actor_reward_and_terminal_value_share_anchor, st.tuples(shift, small)

    no_reset = patch.object(cases.ScriptedZoo, "reset_envs", lambda self, ids: None)
    periods = st.lists(small, min_size=1, max_size=4)
    yield "missing reset", no_reset, tests.test_unseen_resets_and_partial_final_batches, st.tuples(periods, small)

    def wrong_cell(text, report, *args):
        assert tests.endpoint_pair(report) in text

    check = patch.object(tests, "check_report_rows", wrong_cell)
    yield (
        "match outside cell",
        check,
        tests.test_final_round_must_be_in_correct_table_cell,
        st.tuples(integer(2, 7), small),
    )

    def forget_pairs(model):
        model.geom_margin.fill(0)
        model.geom_gap.fill(0)

    margin = patch.object(tests, "_clear_contact_margins", forget_pairs)
    scales = st.sampled_from([1e-4, 0.1])
    yield "uncleared pair gaps", margin, tests.test_multiccd_margins_and_gaps, st.tuples(small, small, scales)

    original_add = storage.TargetEpisodeBuffer.add_episode

    def borrowed(self, state, *columns):
        original_add(self, state, *columns)
        self.episodes[-1]["state_vec"] = state.detach()

    alias = patch.object(storage.TargetEpisodeBuffer, "add_episode", borrowed)
    yield (
        "reused logger storage", alias, storage.test_buffer_owns_snapshots_when_a_logger_reuses_its_inputs,
        st.tuples(integer(2, 10), st.just(0), st.booleans()),
    )

    sample = storage.TargetEpisodeBuffer.sample_wm_windows

    def strict(self, batch, horizon, hist=50):
        if self.episodes and max(len(e["obs"]) for e in self.episodes) <= horizon + 1:
            return None
        return sample(self, batch, horizon, hist)

    exclude = patch.object(storage.TargetEpisodeBuffer, "sample_wm_windows", strict)
    yield "minimal window lost", exclude, storage.test_exact_horizon_and_cache_invalidation, st.tuples(small, small)

    roles = patch.object(rollout, "capture", lambda stream: rollout.nullcontext())
    states = st.tuples(st.booleans(), st.booleans())
    yield "GC enabled during CUDA capture", roles, rollout.test_graph_capture_defers_warp_finalizers_and_restores_gc, states

    def too_short(start, stop, stride, after):
        schedule = rotations(start, stop, stride, after)
        return schedule[: (stop - start - 1) // stride]

    rotations = structure._rotations
    capped = patch.object(structure, "_rotations", too_short)
    boundaries = st.tuples(integer(0, 4), small, small, st.just(False))
    yield "last rotation reused", capped, structure.test_rotation_epoch_count_on_every_resume_boundary, boundaries

    parse = argparse.ArgumentParser.parse_args

    def ignore_specialist(parser):
        opts = parse(parser)
        if opts.alpha_bc is None:
            opts.alpha_bc = 0.5
        return opts

    default = patch.object(argparse.ArgumentParser, "parse_args", ignore_specialist)
    yield (
        "specialist inherits generalist BC", default, inputs.test_specialist_bc_default_never_overrides_an_explicit_value,
        st.tuples(st.booleans(), st.booleans(), st.none()),
    )

    loss = rollout.critic_loss

    def separate(model, batch, **kwargs):
        return loss(model, batch)

    steps = st.tuples(integer(2, 6), small, st.just(True))
    per_step = patch.object(rollout, "critic_loss", separate)
    yield "critic split during pretraining", per_step, rollout.test_value_update_batch_order, steps

    if torch.cuda.is_available():
        yield from cuda_mutants()


def ppo_mutants():
    def regroup(r, v, ids, done, gamma, lam):
        if done.shape != r.shape:
            raise ValueError
        live = torch.nn.functional.pad(ids[:-1] == ids[1:], (0, 1)) & ~done
        a = r + gamma * torch.where(live, v.roll(-1), 0.) - v
        weight = live.float() * (gamma * lam)
        span = 1
        while span < len(r):
            a = a + weight * a.roll(-span)
            weight = weight * weight.roll(-span)
            span *= 2
        return a, a + v

    rounds = patch.object(algebra, "generalized_advantage", regroup)
    lengths = st.integers(4, 40)
    yield "PPO sum regrouped", rounds, algebra.test_advantage_preserves_original_rounding, st.tuples(lengths, lengths)
    cached = patch.object(algebra, "_ppo_reference", lambda env, ix: env.get_reference_frames(ix))
    yield "cached PPO FK", cached, algebra.test_ppo_reference_recomputes_all_reward_fields_in_one_batch, st.tuples(lengths)


def cuda_mutants():
    width, exponent = st.integers(1, 8), st.integers(127, 140)

    def slices(obs, actions):
        full = torch.cat((obs, actions), -1)
        return full[:, :40:5], full[:, 40:]

    def scatter(fk, q):
        return q.index_select(-1, fk._slots) - fk._qref

    history = patch.object(rollout, "history_groups", slices)
    hinge = patch.object(structure.DifferentiableFK, "_hinge_angles", scatter)
    yield "history adjoint changed", history, rollout.test_history_adjoint_matches_recorded_indexing, st.tuples(width, exponent)
    shapes = st.tuples(st.integers(0, 30), width, exponent)
    yield "hinge adjoint flushed", hinge, structure.test_injective_hinges_preserve_small_gradients, shapes


def counterexample(fault, test, inputs):
    check = test.hypothesis.inner_test

    def fails(args):
        with fault:
            try:
                check(*args)
            except (AssertionError, pytest.fail.Exception):
                return True
        return False

    # A witness must pass on the actual implementation and fail on the mutant.
    cfg = settings(max_examples=100, deadline=None, database=None, derandomize=True)
    witness = find(inputs, fails, settings=cfg)
    check(*witness)
    assert fails(witness)
    return {"property": test.__name__, "witness": witness}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    report = {}
    for name, fault, test, inputs in mutants():
        report[name] = counterexample(fault, test, inputs)
        print("Caught", name, report[name]["witness"], flush=True)
    args.result.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
