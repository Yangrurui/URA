"""Property regressions for the defects recoverable from the URA handoff, code and audits."""

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, strategies as st

from regression_cases import (
    check_actor_iterations,
    check_eval_lengths,
    check_reference,
    check_rotation,
    check_unseen_reset,
)
from report_rows import check_report_rows, endpoint_pair
from ura.train.pretrain_envs import _clear_contact_margins


@given(st.integers(2, 30), st.integers(1, 5), st.integers(1, 5), st.booleans())
def test_rotation_discards_other_morphologies(capacity, width, new_width, resample):
    check_rotation(capacity, width, new_width, resample)


@given(st.integers(2, 8))
def test_every_actor_step_restores_gradients(steps):
    check_actor_iterations(steps)


@given(st.lists(st.tuples(st.integers(2, 50), st.integers(0, 55)), min_size=1, max_size=12))
def test_ragged_eval_counts_transitions_including_first_fall(cases):
    check_eval_lengths(*zip(*cases))


@given(st.lists(st.integers(1, 60), min_size=2, max_size=8), st.integers(0, 33))
def test_reference_window_stays_in_clip(lengths, distance):
    check_reference(lengths, (0, 0), distance)


@given(st.tuples(st.integers(-100, 100), st.integers(-100, 100)), st.integers(0, 10))
def test_actor_reward_and_terminal_value_share_anchor(shift, distance):
    check_reference((8, 5, 11), shift, distance)


@given(st.lists(st.integers(1, 11), min_size=1, max_size=7), st.integers(1, 120))
def test_unseen_resets_and_partial_final_batches(periods, budget):
    check_unseen_reset(periods, budget)


@given(st.integers(2, 14), st.integers(1, 9999))
def test_final_round_must_be_in_correct_table_cell(count, seed):
    clip = "dance1_subj2_peak20s"
    rounds = [
        dict(round=i, wm_before=dict(target_nse_32=seed / 10000), wm_after=dict(target_nse_32=i / 10000))
        for i in range(1, count + 1)
    ]
    report = dict(
        rounds=rounds,
        config=dict(num_rounds=count),
        after={clip: dict(mpjpe_cm=2.0, g_mpjpe_cm=3.0, joint_mae_rad=0.1)},
    )
    pair = endpoint_pair(report)
    correct = f"### 1.3 Results\n| Ablation: no_value | 0 | 1 | 2.00 | 3.00 | 0.1000 | {pair} |\n"
    check_report_rows(correct, report, clip, "no_value")
    wrong = correct.replace(pair, f"{seed / 10000:.4f} → {(count - 1) / 10000:.4f}")
    with pytest.raises(ValueError):
        check_report_rows(wrong + f"Unrelated text {pair}", report, clip, "no_value")
    with pytest.raises(ValueError):
        endpoint_pair(dict(report, rounds=rounds[:-1]))


@given(st.integers(1, 32), st.integers(0, 20), st.floats(1e-10, 0.5))
def test_multiccd_margins_and_gaps(ngeom, npair, margin):
    model = SimpleNamespace(
        geom_margin=np.full(ngeom, margin),
        geom_gap=np.full(ngeom, margin),
        pair_margin=np.full(npair, margin),
        pair_gap=np.full(npair, margin),
        geom_friction=np.ones(ngeom),
        npair=npair,
    )
    _clear_contact_margins(model)
    for field in ("geom_margin", "geom_gap", "pair_margin", "pair_gap"):
        assert not getattr(model, field).any()
    assert model.geom_friction.all()
