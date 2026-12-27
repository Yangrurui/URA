"""Optional small CUDA operators for the frozen, BF16 Adam rollout on s92."""

import os
import warnings
from functools import lru_cache

import torch


_COMMON = r"""
using bf = unsigned short;
__device__ __forceinline__ float fp(bf x) { return __uint_as_float(unsigned(x) << 16); }
__device__ __forceinline__ bf cast(float x) {
    bf y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

// Match ATen's aligned four-float loads, lane accumulators and shuffle order.
__device__ float row_sum(const float (&x)[8]) {
    float s = x[0] + x[4];
    #pragma unroll
    for (int i=1; i<4; ++i) s += (x[i] + x[i+4]);
    #pragma unroll
    for (int d=1; d<32; d*=2) s += __shfl_down_sync(0xffffffff, s, d);
    return __shfl_sync(0xffffffff, s, 0);
}
"""

_RMS_SOURCE = r"""
__global__ void rms(const bf *x, const float *weight, void *y, float *inv,
                    const void *dy, bf *dx, bf *dn, float eps, int backward,
                    int parts, const bf *db, const bf *dc) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int offset = row * 256;
    float v[8], g[8], part[8];
    #pragma unroll
    for (int i=0; i<8; ++i) {
        int k = 4*threadIdx.x + 128*(i/4) + i%4;
        v[i] = fp(x[offset+k]);
        if (backward) {
            int j = offset+k;
            float d = parts == 1 ? ((const float *)dy)[j] : fp(((const bf *)dy)[j]) + fp(db[j]);
            if (parts == 3) d += fp(dc[j]);
            g[i] = fp(cast(d * weight[k]));
            part[i] = fp(cast(g[i] * v[i]));
        } else {
            part[i] = v[i] * v[i];
        }
    }
    float sum = row_sum(part);
    float r = backward ? inv[row] : rsqrtf(sum / 256.0f + eps);
    if (!backward && threadIdx.x == 0) inv[row] = r;
    float scale = (-0.5f * fp(cast(sum))) * (r*r*r) / 256.0f;
    float rounded = fp(cast(r));
    #pragma unroll
    for (int i=0; i<8; ++i) {
        int k = 4*threadIdx.x + 128*(i/4) + i%4;
        if (backward) {
            dx[offset+k] = cast(g[i] * rounded);
            dn[offset+k] = cast(scale * (2.0f*v[i]));
        } else {
            float h = fp(cast(v[i] * rounded)) * weight[k];
            if (parts == 1) ((float *)y)[offset+k] = h;
            else ((bf *)y)[offset+k] = cast(h);
        }
    }
}
"""

_ROPE = r"""
__global__ void rotate(const bf *x, const bf *c, const bf *s, bf *y, int heads, int len,
                       int batch_stride, int head_stride, int time_stride, int backward) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = i % 32;
    int t = (i / 32) % len;
    int bh = (i / 32) / len;
    int off = (bh/heads)*batch_stride + (bh%heads)*head_stride + t*time_stride + 2*lane;
    float a = fp(x[off]), b = fp(x[off+1]);
    float cos = fp(c[32*t+lane]), sin = fp(s[32*t+lane]);
    if (backward) sin = -sin;
    y[2*i] = cast(fp(cast(a*cos)) - fp(cast(b*sin)));
    y[2*i+1] = cast(fp(cast(a*sin)) + fp(cast(b*cos)));
}
"""


_GATE = r"""
__global__ void gate(const bf *x, const bf *u, const bf *grad, bf *a, bf *b,
                     int stride, int backward) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = (i / 1024)*stride + i%1024;
    float v = fp(x[j]), up = fp(u[j]), den = 1.0f + expf(-v);
    float h = fp(cast(v / den));
    if (!backward) {
        a[i] = cast(h * up);
        return;
    }
    float d = fp(grad[i]), sig = 1.0f / den;
    a[i] = cast(fp(cast(d * up)) * sig * fmaf(v, 1.0f - sig, 1.0f));
    b[i] = cast(d * h);
}
"""


def _launch(op, grid, block, args):
    # A fresh autograd worker can have no current driver context.
    with torch.cuda.device(args[0].device):
        torch.cuda.current_blas_handle()
        op(grid=grid, block=block, args=args)


def _projection_grads(grads, matrix):
    # The fused layout change returns Q, K, V as three adjacent views. Batched
    # GEMM preserves the K=256 reduction. K=1024 in the MLP needs separate GEMMs.
    batch = grads[0]._base
    if (len(grads) == 3 and matrix.shape == (768, 256) and matrix.is_contiguous()
            and batch is not None and batch.is_contiguous() and batch.shape == (3, *grads[0].shape)
            and grads[0].numel() // 256 in (32, 64, 128, 256, 320, 512, 640)
            and all(g._base is batch and g.is_contiguous() and not g.is_neg() and g.storage_offset() == i * g.numel()
                    for i, g in enumerate(grads))):
        products = torch.bmm(batch.view(3, -1, 256), matrix.view(3, 256, 256))
        return list(reversed(products.unbind()))
    branches = zip(grads, matrix.chunk(len(grads)), strict=True)
    return [g.reshape(-1, w.shape[0]) @ w for g, w in reversed(tuple(branches))]


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, norm_input, weight, eps, op, matrix, parts):
        y = torch.empty_like(x, dtype=torch.float32 if matrix is None else torch.bfloat16)
        inv = weight.new_empty(x.numel() // 256)
        grid = (len(inv) // 4, 1, 1)
        _launch(op, grid, (32, 4, 1), [x, weight, y, inv, y, x, x, float(eps), 0, parts, x, x])
        ctx.save_for_backward(x, weight, inv, matrix)
        ctx.op, ctx.grid = op, grid
        if matrix is not None:
            return torch.nn.functional.linear(y, matrix).chunk(parts, -1)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        x, weight, inv, matrix = ctx.saved_tensors
        # Accumulate per-branch BF16 products in FP32 in reverse order.
        if matrix is None:
            inputs = [grads[0].contiguous()]
        else:
            inputs = _projection_grads(grads, matrix)
        a, b, c = inputs + [x] * (3 - len(inputs))
        dx, dn = torch.empty_like(x), torch.empty_like(x)
        _launch(ctx.op, ctx.grid, (32, 4, 1), [x, weight, x, inv, a, dx, dn, 0.0, 1, len(inputs), b, c])
        return dx, dn, None, None, None, None, None


def _rotate(op, x, cos, sin, backward):
    y = x.new_empty(x.shape)
    _, heads, length, _ = x.shape
    args = [x, cos, sin, y, heads, length, *x.stride()[:3], int(backward)]
    _launch(op, (x.numel() // 512, 1, 1), (256, 1, 1), args)
    return y


class _RoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, op):
        ctx.save_for_backward(cos, sin)
        ctx.op = op
        return _rotate(op, x, cos, sin, False)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        if grad.stride(-1) != 1 or sum(n*s for n, s in zip(grad.shape, grad.stride())) >= 2**31:
            grad = grad.contiguous()
        return _rotate(ctx.op, grad, *ctx.saved_tensors, True), None, None, None


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, u, op):
        ctx.save_for_backward(x, u)
        ctx.grid, ctx.op = (x.numel() // 256, 1, 1), op
        y = x.new_empty(x.shape)
        _launch(op, ctx.grid, (256, 1, 1), [x, u, y, y, y, x.stride(0), 0])
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, u = ctx.saved_tensors
        dx, du = x.new_empty(x.shape), u.new_empty(u.shape)
        _launch(ctx.op, ctx.grid, (256, 1, 1), [x, u, grad.contiguous(), dx, du, x.stride(0), 1])
        return dx, du, None


def gate(binding, x, u):
    if binding is None or x.dtype != torch.bfloat16 or x.shape[-1] != 1024:
        return None
    device, op = binding
    if (x.device != device or u.device != device or u.dtype != x.dtype or u.shape != x.shape
            or not 0 < x.numel() < 2**30):
        return None
    # The packed projection returns two adjacent views with a shared row stride.
    a, b = x.reshape(-1, 1024), u.reshape(-1, 1024)
    if a.stride() != b.stride() or a.stride(1) != 1 or len(a) * a.stride(0) >= 2**31:
        return None
    return _Gate.apply(a, b, op).view_as(x)


@lru_cache(maxsize=4)
def compile_ops(device):
    with torch.cuda.device(device):
        common = dict(header_code=_COMMON, nvcc_options=["--fmad=false"])
        return (torch.cuda._compile_kernel(_RMS_SOURCE, "rms", **common),
                torch.cuda._compile_kernel(_ROPE, "rotate", **common),
                torch.cuda._compile_kernel(_GATE, "gate", **common))


def supported(device):
    return (
        device.type == "cuda" and hasattr(torch.cuda, "_compile_kernel")
        and os.getenv("URA_FUSED_BF16", "1") == "1" and torch.__version__.startswith("2.9.")
        and torch.cuda.get_device_capability(device) == (8, 9)
    )


def prepare(wav):
    """Opt in only the local adaptation model and the validated runtime."""
    from ura._rotations import compile_rotation
    from . import _heads
    from .wav_transformer import MoTLayer, RMSNorm, SwiGLU

    device = wav.pos_old.device
    if not supported(device):
        return False
    try:
        rms, rope, activation = compile_ops(device)
        rotation = compile_rotation(device)
        heads = _heads.compile_heads(device) if os.getenv("URA_JOIN_HEADS", "1") == "1" else None
    except (OSError, RuntimeError) as exc:
        warnings.warn(f"NVRTC unavailable, using PyTorch operators: {exc}", RuntimeWarning, stacklevel=2)
        return False
    wav._rotations = rotation
    for layer in wav.modules():
        if isinstance(layer, RMSNorm):
            layer._rms_op = device, rms
        if isinstance(layer, MoTLayer):
            layer._rope_op = device, rope
            layer._heads_op = (device, heads) if heads is not None else None
        if isinstance(layer, SwiGLU):
            layer._gate_op = device, activation
    return True


def norm(op, x, weight, eps, matrix=None, parts=1):
    device, kernel = op
    rows = x.numel() // 256
    if matrix is not None and (parts not in (2, 3) or matrix.requires_grad or matrix.dtype != torch.bfloat16
                               or matrix.device != device or matrix.ndim != 2 or matrix.shape[1] != 256
                               or not matrix.shape[0] or matrix.shape[0] % parts):
        return None
    if matrix is None and parts != 1:
        return None
    if (x.shape[-1] == 256 and rows >= 32 and rows % 4 == 0 and x.numel() < 2**31
            and x.dtype == torch.bfloat16 and x.device == device and x.is_contiguous()
            and weight.dtype == torch.float32 and weight.device == device and weight.shape == (256,)
            and weight.is_contiguous() and not weight.requires_grad):
        # The residual has accumulated when the two BF16 adjoints arrive.
        # Autograd must add each contribution to it separately, in order.
        return _RMS.apply(x, x, weight, eps, kernel, matrix, parts)
    return None


def rotate(op, x, positions):
    device, kernel = op
    if (x.ndim != 4 or x.shape[-1] != 64 or x.stride(-1) != 1 or x.device != device or x.dtype != torch.bfloat16
            or not x.numel() or x.numel() % 512 or x.numel() >= 2**31 or not isinstance(positions, tuple)
            or len(positions) != 2 or sum(n * s for n, s in zip(x.shape, x.stride())) >= 2**31):
        return None
    if not all(t.device == device and t.shape == (x.shape[2], 32) and t.is_contiguous()
               and not t.requires_grad for t in positions):
        return None
    return _RoPE.apply(x, positions[0].bfloat16(), positions[1].bfloat16(), kernel)


class FrozenLinear(torch.nn.Module):
    """Cast frozen linear weights once per rollout instead of once per layer invocation."""

    def __init__(self, wav, fn):
        super().__init__()
        self.wav = wav
        self.fn = fn

    def forward(self, *args):
        return self.fn(self.wav, *args)

    def _pack(self, params, roles):
        for i in range(len(self.wav.layers)):
            for role in roles:
                prefix = f"wav.layers.{i}.{role}."
                params[prefix + "_qkv"] = torch.cat([params[prefix + f"w_{k}.weight"] for k in "qkv"])
                params[prefix + "ffn._gate_up"] = torch.cat([
                    params[prefix + f"ffn.w_{k}.weight"] for k in ("gate", "up")
                ])

    def run(self, *args, policy=False):
        # Do not convert RMSNorm, the state buffers or the FP32 critic update.
        # Capture these casts inside the graph so calibration changes are visible.
        used = set(self.wav.context_parameters())
        if policy:
            used.update(self.wav.world_model_parameters())
            used.update(self.wav.value_parameters())
        params = {
            f"{name}.{key}": param.bfloat16()
            for name, layer in self.named_modules() if isinstance(layer, torch.nn.Linear)
            for key, param in layer.named_parameters() if param in used and not param.requires_grad
        }
        cfg = self.wav.cfg
        if (getattr(self.wav, "_rotations", None) is not None and (not policy or len(args[2]["state_0"]) == 32)
                and (cfg.d_model, cfg.d_ff) == (256, 1024) and not any(p.requires_grad for p in used)):
            self._pack(params, ("wm", "ctx") if policy else ("ctx",))
        return torch.func.functional_call(self, params, args)


def predict(fn, wav, batch, kappa, mask, scale, bf16):
    args = batch, kappa, mask, scale, bf16
    if (bf16 and getattr(wav, "_rotations", None) is not None and len(batch["state_0"]) == 64
            and os.getenv("URA_PACK_CALIBRATION", "1") == "1"
            and not any(p.requires_grad for p in wav.context_parameters())):
        return FrozenLinear(wav, fn).run(*args)
    return fn(wav, *args)
