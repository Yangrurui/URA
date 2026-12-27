"""Optional FP32 geometry kernels, scoped to the adaptation forward pass."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch


_active = ContextVar("ura_rotation_ops", default=None)
_SOURCE = r"""
__global__ void rotations(const float *x, float *y, const float *grad,
                          int n, int mode, int backward) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int input = mode == 0 ? 4 : 9, output = mode == 2 ? 4 : 9;
    x += i*input;
    y += i*(backward ? input : output);
    if (backward) grad += i*output;
    if (mode == 2) {
        // Select the same (first maximum) candidate as mat_to_quat. Only
        // its three off-diagonal quotients receive gradient through gather.
        float a=x[0], b=x[4], c=x[8];
        float t[4] = {1+a+b+c, 1+a-b-c, 1-a+b-c, 1-a-b+c};
        int k=0;
        float root[4];
        #pragma unroll
        for (int j=0; j<4; ++j) {
            root[j]=sqrtf(t[j]<1.e-10f ? 1.e-10f : t[j]);
            if (root[j]>root[k] || (isnan(root[j]) && !isnan(root[k]))) k=j;
        }
        float den=2*root[k];
        float d=backward ? grad[k] : 0;
        if (!backward) y[k]=root[k]*0.5f;
        const int pairs[3][2]={{7,5},{2,6},{3,1}};
        #pragma unroll
        for (int j=3; j>=0; --j) {
            if (j==k) continue;
            int p=(k^j)-1;
            int u=pairs[p][0], v=pairs[p][1];
            float sign=(k==0 || j==0) ? -1 : 1;
            float value=(x[u]+sign*x[v])/den;
            if (backward) {
                y[u]=grad[j]/den;
                y[v]=sign*y[u];
                d+=4*(-grad[j]*(value/den));
            } else {
                y[j]=value;
            }
        }
        if (backward) {
            float dx=(0.5f*d)/den;
            y[0]=(k==0 || k==1) ? dx : -dx;
            y[4]=(k==0 || k==2) ? dx : -dx;
            y[8]=(k==0 || k==3) ? dx : -dx;
        }
        return;
    }
    if (mode == 0) {
        float w=x[0], a=x[1], b=x[2], c=x[3];
        if (!backward) {
            y[0] = 1-2*(b*b+c*c); y[1] = 2*(a*b-w*c); y[2] = 2*(a*c+w*b);
            y[3] = 2*(a*b+w*c); y[4] = 1-2*(a*a+c*c); y[5] = 2*(b*c-w*a);
            y[6] = 2*(a*c-w*b); y[7] = 2*(b*c+w*a); y[8] = 1-2*(a*a+b*b);
            return;
        }
        // Match the reverse traversal of the nine shared quadratic terms.
        float g[9];
        for (int k=0; k<9; ++k) g[k]=2*grad[k];
        float wc=g[3]-g[1], wb=g[2]-g[6], wa=g[7]-g[5];
        float bc=g[7]+g[5], ac=g[6]+g[2], ab=g[3]+g[1];
        float cc=-g[4]-g[0], bb=-g[8]-g[0], aa=-g[8]-g[4];
        y[0] = wc*c + wb*b + wa*a;
        y[1] = wa*w + ac*c + ab*b + aa*a + aa*a;
        y[2] = wb*w + bc*c + ab*a + bb*b + bb*b;
        y[3] = wc*w + bc*b + ac*a + cc*c + cc*c;
        return;
    }
    float fx=x[0], fy=x[3];
    // ATen divides by the scalar 0.20 by multiplying its reciprocal.
    float t=(0.25f-(fx*fx+fy*fy))*5.0f;
    float w=t<0 ? 0 : (t>1 ? 1 : t);
    float sign=x[8]>=0 ? 1 : -1;
    float u=fx+w*sign*x[4], v=fy-w*sign*x[1];
    float len=sqrtf(u*u+v*v+1.e-6f);
    float c=u/len, s=v/len;
    if (!backward) {
        y[0]=c; y[1]=-s; y[2]=0;
        y[3]=s; y[4]=c; y[5]=0;
        y[6]=0; y[7]=0; y[8]=1;
        return;
    }
    float dc=grad[4]+grad[0], ds=grad[3]-grad[1];
    float dr2=(-ds*(s/len)-dc*(c/len))/(len*2);
    float du=dc/len+dr2*u+dr2*u, dv=ds/len+dr2*v+dr2*v;
    float dw=((-dv*x[1])*sign+(du*x[4])*sign);
    float dn=(t>=0 && t<=1) ? -dw*5.0f : 0;
    y[0]=du+dn*fx+dn*fx; y[1]=-dv*(w*sign); y[2]=0;
    y[3]=dv+dn*fy+dn*fy; y[4]=du*(w*sign); y[5]=0;
    y[6]=0; y[7]=0; y[8]=0;
}
"""


@lru_cache(maxsize=4)
def compile_rotation(device):
    with torch.cuda.device(device):
        return device, torch.cuda._compile_kernel(_SOURCE, "rotations", nvcc_options=["--fmad=false"])


@contextmanager
def using(kernel):
    """Only the local call tree sees this model's kernel. Backward saves its own handle."""
    token = _active.set(kernel)
    try:
        yield
    finally:
        _active.reset(token)


def _run(op, x, mode, grad=None):
    n = x.shape[0]
    shape = (n, 4) if mode == 2 else (n, 3, 3)
    out = x.new_empty(shape) if grad is None else torch.empty_like(x)
    incoming = x if grad is None else grad.contiguous()
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        op(grid=((n+127)//128, 1, 1), block=(128, 1, 1),
           args=[x, out, incoming, n, mode, int(grad is not None)])
    return out


class _Rotation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, op, mode):
        ctx.save_for_backward(x)
        ctx.op, ctx.mode = op, mode
        return _run(op, x, mode)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return _run(ctx.op, x, ctx.mode, grad), None, None


TO_MATRIX, HEADING, TO_QUAT = range(3)


def transform(x, mode):
    binding = _active.get()
    if binding is None:
        return None
    device, op = binding
    tail = (4,) if mode == TO_MATRIX else (3, 3)
    if (x.device != device or x.dtype != torch.float32 or x.shape[1:] != tail
            or not x.is_contiguous() or not 0 < len(x) < 2**27):
        return None
    return _Rotation.apply(x, op, mode)
