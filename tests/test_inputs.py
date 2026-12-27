"""Contracts at the motion-file and training CLI boundaries."""

import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, strategies as st

from scripts import run_ura_adapt
from ura.bench.clips import ClipSpec, load_clip_arrays
from ura.zoo import harvest_commercial


@given(st.booleans(), st.sampled_from(["compile", "reject", "accept"]))
def test_only_validated_xml_replaces_a_model(existing, outcome):
    from types import SimpleNamespace

    xml = "<mujoco/>" if outcome != "compile" else "<bad"
    spec = SimpleNamespace(to_xml=lambda: xml)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "robot.xml"
        if existing:
            path.write_text("previous")
        check = nullcontext() if outcome == "accept" else pytest.raises(ValueError)
        with check, harvest_commercial._validated_xml(path, spec) as (_, draft):
            assert Path(draft).read_text() == xml
            assert path.exists() == existing
            if outcome == "reject":
                raise ValueError("failed acceptance")
        expected = xml if outcome == "accept" else "previous" if existing else None
        actual = {p.name: p.read_text() for p in path.parent.iterdir()}
        assert actual == ({} if expected is None else {path.name: expected})


@given(st.booleans(), st.booleans(), st.one_of(st.none(), st.sampled_from([0., 0.125, 0.5, 1., 2.])))
def test_specialist_bc_default_never_overrides_an_explicit_value(specialist, generalist, bc):
    args = ["run_ura_adapt", "--no_bf16"]
    if specialist:
        args.extend(["--specialist_dance", "solo"])
    if generalist:
        args.append("--generalist")
    if bc is not None:
        args.extend(["--alpha_bc", str(bc)])
    with patch.object(sys, "argv", args), patch.object(run_ura_adapt, "run_ura_adaptation") as run:
        run_ura_adapt.main()
    cfg, = run.call_args.args
    default = 0. if specialist else 0.5
    assert cfg.alpha_bc == (default if bc is None else bc)
    assert cfg.specialist_clip_id == ("solo" if specialist else None)
    assert not cfg.use_bf16


@given(st.booleans(), st.integers(1, 20), st.integers(0, 6), st.permutations(("b", "a", "d", "c")))
def test_motion_layouts_preserve_half_open_slice_and_joint_order(base, length, start, target):
    count = length + start + 3
    positions = np.arange(3 * count).reshape(count, 3)
    quat = np.arange(4 * count).reshape(count, 4)
    joints = np.arange(4 * count).reshape(count, 4) + 1000
    schema = dict(base_pos_w=positions, base_quat_w=quat, framerate=50)
    if not base:
        schema = dict(body_pos_w=positions[:, None], body_quat_w=quat[:, None], fps=[50])
    with TemporaryDirectory() as directory:
        path = Path(directory) / "motion.npz"
        np.savez(path, **schema, joint_pos=joints, joint_names=list("abcd"))
        spec = ClipSpec("clip", "suite", str(path), start, start + length)
        pos, root, q, fps = load_clip_arrays(spec, target)
    frames = slice(start, start + length)
    np.testing.assert_array_equal(pos, positions[frames])
    np.testing.assert_array_equal(root, quat[frames])
    np.testing.assert_array_equal(q, joints[frames][:, [ord(name) - ord("a") for name in target]])
    assert fps == 50


@given(st.integers(0, 4), st.integers(0, 191))
def test_incomplete_video_keeps_the_last_good_file(prefix, short):
    from scripts.render_videos import _encode_mp4

    with TemporaryDirectory() as directory:
        path = Path(directory) / "test.mp4"
        path.write_bytes(b"complete")
        frames = [bytes(192)] * prefix + [bytes(short)]
        with pytest.raises(ValueError, match="Invalid RGB"):
            _encode_mp4(path, 8, 8, 25, frames)
        assert path.read_bytes() == b"complete"
        assert list(path.parent.iterdir()) == [path]


@given(st.integers(2, 60), st.integers(0, 40), st.integers(2, 50), st.integers(0, 10))
def test_motion_packing_keeps_one_velocity_neighbor_inside_source(length, offset, width, gap):
    import torch
    from ura.zoo.retarget import _motion_slices, _finite_diff_per_clip

    starts = np.asarray([0, length + gap])
    ends = starts + length - 1
    first = offset % (length - 1)
    windows = [(1, first, first + width), (0, 0, length)]
    qpos = np.arange(ends[-1] + 1, dtype=np.float64)[:, None] ** 2
    frames, lo, extended, visible = _motion_slices(qpos, starts, ends, windows)
    actual = _finite_diff_per_clip(torch.from_numpy(frames), torch.tensor(lo), torch.tensor(extended), 0.02)
    full = _finite_diff_per_clip(torch.from_numpy(qpos), torch.tensor(starts), torch.tensor(ends), 0.02)
    for index, (clip, start, stop) in enumerate(windows):
        expected = slice(starts[clip] + start, min(starts[clip] + stop, ends[clip] + 1))
        take = slice(lo[index], visible[index] + 1)
        np.testing.assert_array_equal(frames[take], qpos[expected])
        assert extended[index] - visible[index] == int(stop < length)
        assert torch.equal(actual[take], full[expected])
