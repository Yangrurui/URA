"""Trace a small window of the real adaptation workload, never a timing benchmark."""

import json
import os
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from scripts.run_ura_adapt import main
from ura.adapt import ura_adapt as adapt
from ura.bench.mismatch_env import BlackBoxTargetEnv
from ura.graph import BackwardReplay
from ura.model import imagination as imag
from ura.model import wav_transformer as layers
from ura.model.wav_transformer import WAVTransformer
from ura.reference import Reference


@contextmanager
def trace(label):
    """Synchronize boundaries and export Kineto directly to avoid Python event expansion."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function("ura/" + label):
            yield
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    path = Path(label + ".trace.json")
    prof.export_chrome_trace(str(path))
    print("trace", label, "elapsed", elapsed, "size", path.stat().st_size, flush=True)


def mark(fn, name):
    @wraps(fn)
    def call(*args, **kwargs):
        with record_function("ura/" + name):
            return fn(*args, **kwargs)
    return call


@contextmanager
def annotations():
    with ExitStack() as patches:
        for owner, name in (
            (adapt, "imagine"), (adapt, "critic_loss"), (adapt, "prediction_loss"),
            (imag, "_score"), (imag, "integrate_state"), (imag, "history_groups"),
            (imag, "compute_tracking_reward_and_done"), (Reference, "window"),
            (layers.RMSNorm, "forward"), (layers, "_apply_rope"), (layers.SwiGLU, "forward"),
            (layers.RoleSubLayer, "qkv"), (layers.F, "scaled_dot_product_attention"),
            (WAVTransformer, "forward_wm_step"), (WAVTransformer, "forward_value"),
            (WAVTransformer, "encode_wm_context"), (WAVTransformer, "_encode_context"), (WAVTransformer, "predict_delta_from_cache"),
            (adapt.PartyMimicExternalBridge, "forward_canonical"),
            (adapt.PartyMimicExternalBridge, "bc_anchor_loss"),
            (adapt.DifferentiableFK, "forward_state_with_vel"),
            (adapt.DifferentiableFK, "trajectory_bodies"), (adapt.DifferentiableFK, "trajectory_row"),
            (torch.Tensor, "backward"),
        ):
            label = owner.__name__ if name == "forward" else name
            patches.enter_context(patch.object(owner, name, mark(getattr(owner, name), label)))
        yield


def run():
    mode = os.environ["URA_OPERATOR_PROFILE"]
    if mode not in ("graph", "eager"):
        raise ValueError(mode)
    counts = {"control": 0, "calibration": 0, "actor": 0}
    timings = {}
    replay = BackwardReplay.__call__
    step = BlackBoxTargetEnv.step

    def measured(graph, backward, batch, params):
        if not params:
            return replay(graph, backward, batch, params)
        name = "actor" if "a_prev_0" in batch else "calibration"
        counts[name] += 1
        if counts[name] == 7:
            with trace(mode + "_" + name):
                if mode == "eager":
                    with annotations():
                        return backward(batch)
                if graph.graph is None:
                    raise RuntimeError("Expected an initialized CUDA graph")
                return replay(graph, backward, batch, params)
        if not 4 <= counts[name] <= 12:
            return replay(graph, backward, batch, params)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = replay(graph, backward, batch, params)
        torch.cuda.synchronize()
        timings.setdefault(name, []).append(1e3 * (time.perf_counter() - t0))
        return out

    def physics(env, *args, **kwargs):
        if env.num_envs != 2 or mode == "eager":
            return step(env, *args, **kwargs)
        counts["control"] += 1
        if counts["control"] == 20:
            with trace("control"):
                return step(env, *args, **kwargs)
        return step(env, *args, **kwargs)

    with patch.object(BackwardReplay, "__call__", measured), patch.object(BlackBoxTargetEnv, "step", physics):
        main()
    stats = dict(mode=mode, counts=counts, samples_ms=timings, peak_bytes=torch.cuda.max_memory_allocated(),
                 torch=torch.__version__, gpu=torch.cuda.get_device_name())
    Path("samples.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
