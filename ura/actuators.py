"""Vectorized PartyMimic actuator controls for fixed motor parameters."""

import inspect
import os
import warnings
from copy import copy

import torch


def vector_control(sim):
    """Build motor tables after applying wear or sampling new nominal gains.

    The stock setup validates control order, delays, symmetry and gain layouts.
    Run it on a copy so compiled post-step functions never replace the caller's
    sensors or termination rules. Use eager Torch to retain FP32 rounding.
    """
    if os.getenv("URA_VECTOR_CONTROL", "1") == "0" or not hasattr(sim, "_init_fast_actor"):
        return None, None
    probe = copy(sim)
    probe._fast_act = probe._fast_ctrl_c = None
    probe._init_fast_actor()
    if probe._fast_act is None:
        return None, None
    return inspect.unwrap(probe._fast_ctrl_c), probe._fast_act


_LIMIT = r"""
__device__ float limit(const float *v, const float *end, const float *slope, int j, float speed) {
    int k = 2*j;
    float a = fmaxf(v[k] - speed, 0.f) * slope[k];
    float b = fmaxf(v[k+1] - speed, 0.f) * slope[k+1];
    return end[j] + (a+b);
}
"""
_ENVELOPE = r"""
__global__ void control(const float *pos, const float *vel, const float *target,
                        const int *qi, const int *vi, const long long *order,
                        const float *kp, const float *kd, const float *cap,
                        const float *mv, const float *me, const float *ms,
                        const float *bv, const float *be, const float *bs,
                        float *result, int count, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int j = i%25, row = i/25;
    float q = pos[row*32 + qi[j]], dq = vel[row*31 + vi[j]];
    float raw = kp[i]*(target[row*stride + order[j]] - q) - kd[i]*dq;
    float drive = limit(mv, me, ms, j, fabsf(dq));
    float brake = limit(bv, be, bs, j, fabsf(dq));
    float high = fminf(dq < 0 ? brake : drive, cap[i]);
    float low = -fminf(dq > 0 ? brake : drive, cap[i]);
    result[i] = raw < low ? low : (raw > high ? high : raw);
}
"""


def _adam_tables(motors, device, width):
    if len(motors) != 12 or not 0 < width < 2**20:
        return False
    shapes = [(25,)] * 3 + [(width, 25)] * 3 + [(25, 2), (25,), (25, 2)] * 2
    types = [torch.int32, torch.int32, torch.int64] + [torch.float32] * 9
    for x, shape, dtype in zip(motors, shapes, types, strict=True):
        if x.device != device or x.shape != shape or x.dtype != dtype or not x.is_contiguous():
            return False
    for x, bound in zip(motors[:3], (32, 31, 25), strict=True):
        if not ((x >= 0) & (x < bound)).all():
            return False
    return all(torch.isfinite(x).all() for x in motors[3:])


def graph_control(stock, motors, data):
    """Fuse the two-segment Adam torque curves for the simulator's fixed control tables."""
    from ura.model._bf16 import supported

    pos, vel = data.qpos[:], data.qvel[:]
    device, width = pos.device, len(pos)
    if os.getenv("URA_FUSED_TORQUE", "1") != "1" or not supported(device):
        return stock
    if pos.shape != (width, 32) or vel.shape != (width, 31) or not _adam_tables(motors, device, width):
        return stock
    if any(x.dtype != torch.float32 or x.device != device or not x.is_contiguous() for x in (pos, vel)):
        return stock
    try:
        with torch.cuda.device(device):
            op = torch.cuda._compile_kernel(_ENVELOPE, "control", header_code=_LIMIT, nvcc_options=["--fmad=false"])
    except (OSError, RuntimeError) as exc:
        warnings.warn(f"NVRTC unavailable, using stock torque curves: {exc}", RuntimeWarning, stacklevel=2)
        return stock

    def apply(qpos, qvel, target, prev, older, lag, sub, *tables):
        if (torch.is_grad_enabled() or lag is not None or target.shape != (width, 25)
                or target.dtype != torch.float32 or target.device != device
                or qpos is not data.qpos or qvel is not data.qvel
                or len(tables) != len(motors) or any(x is not y for x, y in zip(tables, motors))
                or target.stride(1) != 1 or width * target.stride(0) >= 2**31):
            return stock(qpos, qvel, target, prev, older, lag, sub, *tables)
        out = torch.empty_like(motors[3])
        with torch.cuda.device(device):
            op(grid=((out.numel()+127)//128, 1, 1), block=(128, 1, 1),
               args=[qpos[:], qvel[:], target, *motors, out, out.numel(), target.stride(0)])
        return out

    apply.fused_torque = True
    return apply
