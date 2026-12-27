"""Guard motor layout, breakpoints and the conditions for skipping passive sensors."""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from hypothesis import given, settings, strategies as st

from ura import actuators
from ura.bench.mismatch_env import BlackBoxTargetEnv
from ura.model import _bf16


@given(st.sampled_from(["passive", "stateful", "imu", "randomize", "contact", "plugin",
                       "unknown", "callback", "configured", "custom", "disabled"]))
def test_only_passive_observers_can_skip_sensor_writes(mode):
    class BuiltinSensor:
        cfg = object() if mode == "configured" else None

    class CustomSensor(BuiltinSensor):
        pass

    callback = SimpleNamespace(sensor=object() if mode == "callback" else None)
    sensor = CustomSensor() if mode == "custom" else BuiltinSensor()
    env = SimpleNamespace(
        pipe=SimpleNamespace(stateful=mode == "stateful"),
        spec=SimpleNamespace(sensing=SimpleNamespace(imu=object() if mode == "imu" else None)),
        randomize=mode == "randomize",
        w_contact=mode == "contact",
        sim=SimpleNamespace(mj_model=SimpleNamespace(nplugin=int(mode == "plugin")),
                            wp_model=SimpleNamespace(callback=None if mode == "unknown" else callback)),
        scene=SimpleNamespace(sensors={"channel": sensor}),
    )
    module = SimpleNamespace(BuiltinSensor=BuiltinSensor)
    switch = {"URA_SKIP_UNUSED_SENSORS": "0" if mode == "disabled" else "1"}
    with patch.dict(sys.modules, {"mjlab.sensor.builtin_sensor": module}), patch.dict(os.environ, switch):
        assert BlackBoxTargetEnv._skip_unused_sensors(SimpleNamespace(_sim_env=env)) == (mode == "passive")


def tables(n, device):
    order = torch.arange(24, -1, -1, device=device)
    gains = torch.ones((n, 25), device=device)
    v = gains[0, :, None] * gains.new_tensor([1.0, 2.0])
    drive = (v, gains[0], v * 0.375)
    brake = (2 * v, gains[0] * 2, v * 0.6875)
    return ((order + 7).int(), (order + 6).int(), order, gains * 8, gains / 2, gains * 3, *drive, *brake)


@given(st.integers(1, 20), st.integers(0, 11))
def test_reject_corrupt_actuator_tables(width, index):
    device = torch.device("cpu")
    params = list(tables(width, device))
    assert actuators._adam_tables(params, device, width)
    params[index] = params[index].clone()
    params[index].flatten()[0] = -1 if index < 3 else torch.nan
    assert not actuators._adam_tables(params, device, width)


@pytest.fixture(scope="module")
def control():
    if not torch.cuda.is_available() or not _bf16.supported(torch.device("cuda")):
        pytest.skip("requires the validated GPU implementation")
    device = torch.device("cuda:0")
    data = SimpleNamespace(qpos=torch.zeros((4, 32), device=device), qvel=torch.zeros((4, 31), device=device))
    params = tables(4, device)
    stock = lambda *args: None
    fn = actuators.graph_control(stock, params, data)
    if fn is stock:
        pytest.skip("specialized torque curves disabled")
    return data, params, fn


@settings(max_examples=24)
@given(st.integers(0, 65535), st.integers(0, 3))
def test_velocity_sign_limits_and_delayed_view(control, seed, lag):
    data, params, fn = control
    rng = torch.Generator(device="cuda").manual_seed(seed)
    data.qpos.normal_(generator=rng)
    data.qvel.uniform_(-8, 8, generator=rng)
    data.qvel[:, 6:13] = data.qvel.new_tensor([-4, -2, -1, 0, 1, 2, 4])
    target = torch.randn((4, 4, 25), device="cuda", generator=rng)[:, lag]
    args = data.qpos, data.qvel, target, None, None, None, 0, *params
    with torch.enable_grad():
        assert fn(*args) is None
    with torch.no_grad():
        actual = fn(*args)
    qi, vi, order, kp, kd, cap, *curves = params
    speed = data.qvel[:, vi]
    raw = kp * (target[:, order] - data.qpos[:, qi]) - kd * speed

    def envelope(v, end, slope):
        return end + (slope * (v - speed.abs().unsqueeze(-1)).relu()).sum(-1)

    drive, brake = envelope(*curves[:3]), envelope(*curves[3:])
    high = torch.where(speed < 0, brake, drive).minimum(cap)
    low = -torch.where(speed > 0, brake, drive).minimum(cap)
    torch.testing.assert_close(actual, torch.clamp(raw, low, high), rtol=0, atol=0)
