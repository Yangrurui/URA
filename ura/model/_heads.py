"""Fuse history rotation and the head layout change for the frozen Adam rollout."""

from functools import lru_cache

import torch

from . import _bf16


_SOURCE = r"""
__global__ void heads(
        bf *mq, bf *mk, bf *mv, bf *oq, bf *ok, bf *ov,
        bf *rq, bf *rk, bf *rv, bf *sq, bf *sk, bf *sv,
        int ms, int os, int rs, int sb,
        const bf *oc, const bf *on, const bf *rc, const bf *rn,
        bf *q, bf *k, bf *v, int qb, int qh, int qt, int kb, int kh, int kt,
        int vb, int vh, int vt, int backward) {
    int b=blockIdx.x, t=blockIdx.y, role=blockIdx.z;
    int h=threadIdx.x / 32, lane=threadIdx.x % 32;
    bf *tokens, *joined;
    int index, offset;
    if (t<4) {
        tokens=role==0 ? mq : role==1 ? mk : mv;
        offset=t;
        index=(4*b+offset)*ms;
    } else if (t<12) {
        tokens=role==0 ? oq : role==1 ? ok : ov;
        offset=t-4;
        index=(8*b+offset)*os;
    } else if (t<22) {
        tokens=role==0 ? rq : role==1 ? rk : rv;
        offset=t-12;
        index=(10*b+offset)*rs;
    } else {
        tokens=role==0 ? sq : role==1 ? sk : sv;
        offset=0;
        index=b*sb;
    }
    tokens+=index+threadIdx.x*2;
    if (role==0) joined=q+b*qb+h*qh+t*qt;
    else if (role==1) joined=k+b*kb+h*kh+t*kt;
    else joined=v+b*vb+h*vh+t*vt;
    joined+=lane*2;
    const bf *x=backward ? joined : tokens;
    bf *y=backward ? tokens : joined;
    if (role==2 || t<4 || t>=22) {
        y[0]=x[0]; y[1]=x[1];
        return;
    }
    int j=offset*32+lane;
    float cos=fp(t<12 ? oc[j] : rc[j]), sin=fp(t<12 ? on[j] : rn[j]);
    float a=fp(x[0]), d=fp(x[1]);
    if (backward) sin=-sin;
    y[0]=cast(fp(cast(a*cos)) - fp(cast(d*sin)));
    y[1]=cast(fp(cast(a*sin)) + fp(cast(d*cos)));
}
"""


@lru_cache(maxsize=4)
def compile_heads(device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(_SOURCE, "heads", header_code=_bf16._COMMON, nvcc_options=["--fmad=false"])


def _run(op, tokens, tables, joined, backward):
    strides = [tokens[i].stride(1) for i in (0, 3, 6)]
    layout = [s for x in joined for s in x.stride()[:3]]
    args = [*tokens, *strides, tokens[9].stride(0), *tables, *joined, *layout, int(backward)]
    _bf16._launch(op, (len(tokens[0]), 23, 3), (128, 1, 1), args)


class _Heads(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, tables, *tokens):
        ctx.save_for_backward(*tables)
        ctx.op = op
        joined = tuple(tokens[0].new_empty((len(tokens[0]), 4, 23, 64)) for _ in range(3))
        _run(op, tokens, tables, joined, False)
        return joined

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grads):
        grads = tuple(x.resolve_neg() if x.stride(-1) == 1 and max(x.stride()) < 2**23
                      else x.resolve_neg().contiguous() for x in grads)
        batch = len(grads[0])
        tokens = [x for t in (4, 8, 10, 1) for x in grads[0].new_empty((3, batch, t, 256)).unbind(0)]
        _run(ctx.op, tokens, ctx.saved_tensors, grads, True)
        return None, None, *tokens


def _valid_group(group, size, length, device):
    if len(group) != 3 or group[0].ndim != 3:
        return False
    stride = group[0].stride()
    if stride[-1] != 1 or stride[1] not in (256, 768):
        return False
    # State can be the first of two adjacent projections (state and action).
    if stride[0] != length * stride[1] and not (length == 1 and stride[0] == 2 * stride[1]):
        return False
    return all(x.shape == (size, length, 256) and x.stride() == stride and x.device == device
               and x.dtype == torch.bfloat16 and not x.is_neg() for x in group)


def join(binding, groups, rope):
    device, op = binding
    if len(groups) != 4 or len(rope) != 4 or rope[0] is not None or rope[-1] is not None:
        return None
    if not all(isinstance(pair, tuple) and len(pair) == 2 for pair in rope[1:3]):
        return None
    tables = (*rope[1], *rope[2])
    if not all(x.device == device and x.dtype == torch.bfloat16 and x.shape == (n, 32)
               and x.is_contiguous() and not x.requires_grad and not x.is_neg()
               for x, n in zip(tables, (8, 8, 10, 10), strict=True)):
        return None
    batch = len(groups[0][0])
    if batch not in (32, 64) or not all(
            _valid_group(g, batch, n, device) for g, n in zip(groups, (4, 8, 10, 1), strict=True)):
        return None
    return _Heads.apply(op, tables, *(x for g in groups for x in g))
