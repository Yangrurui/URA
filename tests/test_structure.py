"""Geometry, model loading and multi-rank scheduling at API boundaries."""

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from ura.fk import DifferentiableFK
from ura.model import WAVConfig, WAVTransformer
from ura.train.pretrain_wav import _cosine_lr_mult, _resume_lr_mult, _rotations, _zoo_schedule


@given(st.integers(0, 500), st.integers(1, 300), st.integers(0, 75), st.booleans())
def test_rotation_epoch_count_on_every_resume_boundary(start, duration, stride, after):
    expected = []
    for t in range(start + 1, start + duration + 1):
        tick = t - start - 1 if after else t
        if stride and tick > 0 and tick % stride == 0:
            expected.append(t)
    actual = _rotations(start, start + duration, stride, after)
    assert list(actual) == expected
    table = _zoo_schedule(["adam_v2", "a", "b"], len(actual) + 1, 2, 0, after)
    assert len(table[0]) == len(expected) + 1
    assert table[0][len(expected)] == "adam_v2"


@given(st.integers(1, 120), st.integers(0, 150), st.floats(0.03, 2))
def test_learning_rate_continuity_and_plateau(duration, warmup, peak):
    resume = [_resume_lr_mult(i, duration, peak, warmup) for i in range(max(duration, warmup) + 2)]
    decay = [_cosine_lr_mult(i, duration) for i in range(duration + 2)]
    assert resume[warmup] == pytest.approx(peak)
    assert all(a <= b + 1e-14 for a, b in zip(resume[:warmup], resume[1:]))
    for schedule in (resume[warmup:], decay):
        assert all(a >= b for a, b in zip(schedule, schedule[1:]))
        assert schedule[-1] == 0.03


@given(st.booleans(), st.integers(1, 8), st.integers(1, 5))
def test_nominal_mode_skips_even_the_first_dynamics_draw(nominal, width, repeats):
    from scripts.run_step3_unseen_policy import UnseenTargetEnv, ZooRobotPretrainEnv

    def initialize(env, **opts):
        env.num_envs, env.device = width, "cpu"
        env._joint_offset_native = torch.zeros(width, 2)
        env.xi_hidden = torch.zeros(width, 8)
        env.reset_all()

    def reset(env, ids):
        env._randomize_hidden_xi(ids)

    raw = dict(clip_starts=np.arange(34) * 1000, clip_ends=np.arange(1, 35) * 1000)
    with (
        patch.object(ZooRobotPretrainEnv, "__init__", initialize),
        patch.object(ZooRobotPretrainEnv, "reset_envs", reset),
        patch.object(ZooRobotPretrainEnv, "_set_clips"),
        patch.object(ZooRobotPretrainEnv, "_randomize_hidden_xi") as randomize,
        patch("numpy.load", return_value=nullcontext(raw)),
    ):
        env = UnseenTargetEnv("fourier_n1", width, nominal=nominal)
        for _ in range(repeats):
            env.reset_all()
        assert randomize.call_count == int(not nominal)


@given(st.integers(1, 128), st.integers(1, 30), st.integers(1, 10), st.integers(0, 2**30), st.booleans())
def test_shuffled_training_schedule_is_balanced_and_covers_when_possible(n, epochs, ranks, seed, after):
    robots = ["adam_v2", *(f"train_{i}" for i in range(n))]
    before = torch.get_rng_state()
    table = _zoo_schedule(robots, epochs, ranks, seed, after)
    assert torch.equal(before, torch.get_rng_state())
    assert table == _zoo_schedule(robots, epochs, ranks, seed, after)
    assert len(table) == ranks and all(len(row) == epochs for row in table)
    assert table[0][-1] == "adam_v2"
    others = []
    for t, group in enumerate(zip(*table)):
        reserve = t % 2 == int(after) or t == epochs - 1
        assert (group[0] == "adam_v2") == reserve
        assert "adam_v2" not in group[1:]
        others.extend(group[int(reserve) :])
    assert set(others) <= set(robots[1:])
    assert len(set(others)) == min(n, len(others))
    assert others[n:] == others[: max(0, len(others) - n)]


@settings(max_examples=8)
@given(st.integers(1, 3), st.booleans(), st.integers(0, 2**30))
def test_checkpoint_roundtrip_and_reject_missing_keys(depth, as_dict, seed):
    torch.manual_seed(seed)
    cfg = WAVConfig(d_model=32, d_ff=64, n_layers=depth, value_hidden=32)
    original = WAVTransformer(cfg)
    payload = dict(wav_cfg=asdict(cfg) if as_dict else cfg, state_dict=original.state_dict())
    restored = WAVTransformer.from_checkpoint(payload, "cpu")
    assert restored.cfg == cfg
    assert restored.state_dict().keys() == original.state_dict().keys()
    assert all(torch.equal(restored.state_dict()[k], value) for k, value in payload["state_dict"].items())
    del payload["state_dict"]["delta_std"]
    with pytest.raises(RuntimeError, match="delta_std"):
        WAVTransformer.from_checkpoint(payload, "cpu")


@settings(max_examples=15)
@given(st.integers(1, 3), st.integers(0, 2**16), st.integers(1, 5))
def test_morphology_cache_tracks_real_mask_and_frozen_weights(depth, seed, width):
    torch.manual_seed(seed)
    cfg = WAVConfig(d_model=32, d_ff=64, n_layers=depth, value_hidden=32)
    wav = WAVTransformer(cfg)
    kappa = torch.rand(width, cfg.kappa_dim)
    wav.prepare_frozen_context()
    assert wav.frozen_step(kappa) is None
    for p in wav.context_parameters():
        p.requires_grad_(False)
    assert wav.frozen_step(kappa.clone().requires_grad_()) is None
    cached = wav.frozen_step(kappa)
    for _ in range(2):
        args = (torch.randn(width, 8, 99), torch.randn(width, 10, 99),
                torch.randn(width, 4), torch.randn(width, 31))
        expected = wav.forward_wm_step(kappa, *args)
        actual = cached(*args)
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
    wav.wm_ctx_mask[0, -1] = True
    assert wav.frozen_step(kappa) is None
    wav.prepare_frozen_context()
    assert wav.frozen_step(kappa) is None


def hinge_with_markers(path, pivot, reference, slot):
    names = ["root", "arm", *(f"marker{i}" for i in range(12))]
    markers = "".join(f'<body name="{n}" pos=".2 {i * 0.04} .03"/>' for i, n in enumerate(names[2:]))
    path.write_text(f"""
    <mujoco>
      <compiler angle="radian"/>
      <worldbody>
        <body name="root"><freejoint/><geom type="sphere" size=".15"/>
          <body name="arm" pos=".1 0 .5" euler="0 .5 0">
            <joint name="hinge" type="hinge" axis="0 0 1" pos="{pivot} .1 .02" ref="{reference}"/>
            <geom type="sphere" size=".05"/>{markers}
          </body>
        </body>
      </worldbody>
    </mujoco>""")
    return SimpleNamespace(
        name="fixture",
        tracked_body_names=names,
        mjcf_path=str(path),
        native_joint_names=["hinge"],
        native_to_slot=[slot],
    )


@settings(max_examples=24, deadline=None)
@given(st.integers(0, 30), st.integers(1, 16), st.integers(120, 145))
def test_injective_hinges_preserve_small_gradients(slot, width, exponent):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q = torch.zeros(width, 31, device=device, requires_grad=True)
    columns = (slot, (slot + 7) % 31)
    fk = SimpleNamespace(_slot_order=columns, _slots=torch.tensor(columns, device=device), _qref=q.new_zeros(2))
    angles = DifferentiableFK._hinge_angles(fk, q)
    grad, = torch.autograd.grad(angles, q, torch.full_like(angles, 2.0 ** -exponent))
    expected = torch.zeros_like(q)
    expected[:, columns] = 2.0 ** -exponent
    assert torch.equal(grad, expected)


@settings(max_examples=25)
@given(st.integers(-50, 50), st.integers(-25, 25), st.integers(-80, 80), st.integers(0, 30))
def test_fk_pivot_offset_fixed_links_and_autograd_against_mujoco(pivot, reference, angle, slot):
    with TemporaryDirectory() as temp:
        robot = hinge_with_markers(Path(temp) / "arm.xml", pivot / 100, reference / 10, slot)
        model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        fk = DifferentiableFK(robot).double()
    data = mujoco.MjData(model)

    def positions(q):
        data.qpos[-1] = q
        mujoco.mj_kinematics(model, data)
        return torch.tensor(data.xpos[1:].copy())

    q = torch.zeros(31, dtype=torch.float64)
    q[slot] = angle / 10
    speed = torch.ones_like(q)
    root = torch.zeros(3, dtype=q.dtype)
    quat = torch.tensor([1.0, 0, 0, 0], dtype=q.dtype)
    q.requires_grad_()
    actual, _, _, velocity, _ = fk.forward_with_vel(root, quat, root, root, q, speed)
    theta, eps = angle / 10, 1e-5
    numerical = (positions(theta + eps) - positions(theta - eps)) / (2 * eps)
    torch.testing.assert_close(actual, positions(theta), atol=5e-7, rtol=1e-6)
    torch.testing.assert_close(velocity, numerical, atol=5e-7, rtol=1e-6)
    (grad,) = torch.autograd.grad(actual.sum(), q)
    expected = torch.zeros_like(grad)
    expected[slot] = numerical.sum()
    torch.testing.assert_close(grad, expected, atol=5e-6, rtol=1e-5)
