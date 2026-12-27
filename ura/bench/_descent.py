"""Single-warp Cholesky for the 31-DOF Newton and implicit integration systems."""

from functools import lru_cache

import torch


_FACTOR = r"""
// Each lane owns an upper-triangular column. Keep it in registers for the
// forward solve and write its transpose once for the backward solve.
__device__ __forceinline__ float factor_solve(float *a, float rhs) {
    const int j=threadIdx.x;
    float inv=0.f;
    __shared__ float transpose[32][33];
    #pragma unroll
    for (int k=0;k<30;k++) {
        // Match the Warp 1.16 FP32 tile: scale by the hardware reciprocal
        // square root, including the pivot. The last pivot uses sqrt.rn.
        float scale;
        asm("rsqrt.approx.f32 %0,%1;" : "=f"(scale) : "f"(a[k]));
        scale=__shfl_sync(0xffffffff, a[k]>0.f ? scale : 0.f, k);
        float y=a[k]*scale;
        if (k==j) {
            if (!(a[k]>=0.f)) y=__int_as_float(0x7fc00000);
            inv=__frcp_rn(y);
        }
        a[k]=y;
        transpose[j][k]=y;
        #pragma unroll
        for (int i=k+1;i<31;i++) a[i]=fmaf(-y,__shfl_sync(0xffffffff,y,i),a[i]);
    }
    if (j==30) inv=__frcp_rn(__fsqrt_rn(a[30]));
    __syncwarp();
    #pragma unroll
    for (int k=0;k<30;k++) {
        float y=__shfl_sync(0xffffffff, rhs*inv, k);
        if (j>k) rhs=fmaf(-a[k],y,rhs);
    }
    rhs*=inv;
    #pragma unroll
    for (int k=30;k>0;k--) {
        float y=__shfl_sync(0xffffffff, rhs*inv, k);
        if (j<k) rhs=fmaf(-transpose[k][j],y,rhs);
    }
    return j<31 ? rhs*inv : 0.f;
}
"""

_NEWTON = r"""
extern "C" __global__ void direction(const float *h, const float *grad,
    const int *changed, const float *grad2, const float *improvement, const float *tol,
    int nt, const float *inertia, int ni, int limit, float *search, float *search2,
    float *decrement, int *niter, int *active, bool *done, int init) {
    const int j=threadIdx.x, w=blockIdx.x;
    if (done[w]) return;
    if (init || changed[w]) {
        float col[31];
        #pragma unroll
        for (int i=0;i<31;i++) col[i]=i<=j && j<31 ? h[w*1024+i*32+j] : 0.f;
        float g=j<31 ? grad[w*32+j] : 0.f;
        float x=factor_solve(col,g);
        if (j<31) search[w*31+j]=-x;
        float norm=__fmul_rn(x,x), dec=__fmul_rn(x,g);
        #pragma unroll
        for (int k=16;k>0;k>>=1) {
            norm+=__shfl_down_sync(0xffffffff,norm,k);
            dec+=__shfl_down_sync(0xffffffff,dec,k);
        }
        if (!j) {
            search2[w]=norm;
            decrement[w]=dec;
        }
    }
    if (j || init) return;
    float t=tol[w%nt], s=inertia[w%ni]*31.f;
    if (++niter[w]==limit || __fdiv_rn(improvement[w],s)<t ||
            __fdiv_rn(__fsqrt_rn(grad2[w]),s)<t || __fdiv_rn(0.5f*decrement[w],s)<t) {
        done[w]=true;
        atomicSub(active,1);
    }
}
"""

_IMPLICIT = r"""
extern "C" __global__ void implicit(const int *lookup, const float *mass, int stride,
                                    const float *ma, float *acc, const float *dt, int nt,
                                    float *vel, const float *qacc, float *warmstart) {
    const int j=threadIdx.x, w=blockIdx.x;
    float col[31];
    #pragma unroll
    for (int i=0;i<31;i++) {
        int k=lookup[32*i+j];
        col[i]=k<0 ? 0.f : mass[w*stride+k];
    }
    float x=factor_solve(col,j<31 ? ma[w*31+j] : 0.f);
    if (j>=31) return;
    int slot=w*31+j;
    acc[slot]=x;
    vel[slot]=fmaf(x,dt[w%nt],vel[slot]);
    // Warm start uses the constraint solution, not the damped acceleration.
    warmstart[slot]=qacc[slot];
}
"""


@lru_cache(maxsize=4)
def compile_kernels(device):
    with torch.cuda.device(device):
        return (torch.cuda._compile_kernel(_FACTOR + _NEWTON, "direction"),
                torch.cuda._compile_kernel(_FACTOR + _IMPLICIT, "implicit"))


class Factors:
    def __init__(self, m, d):
        import warp as wp

        self.m, self.d = m, d
        columns = wp.to_torch(m.M_colind)
        self.direction, self.integrate = compile_kernels(columns.device)
        # Transpose lower-triangular CSR into a dense upper-triangle lookup.
        self.lookup = columns.new_full((1024,), -1)
        self.lookup[32 * columns + wp.to_torch(m.M_hinit_i)] = torch.arange(
            columns.numel(), dtype=columns.dtype, device=columns.device)

    def solve(self, ctx, active, init):
        import warp as wp

        m, d = self.m, self.d
        tol, inertia = wp.to_torch(m.opt.tolerance), wp.to_torch(m.stat.meaninertia)
        inputs = (ctx.h, ctx.grad, ctx.state_changed_count, ctx.grad_dot, ctx.improvement)
        outputs = (ctx.search, ctx.search_dot, ctx.newton_decrement, d.solver_niter, active, ctx.done)
        self.direction(grid=(d.nworld, 1, 1), block=(32, 1, 1), args=[
            *map(wp.to_torch, inputs), tol, tol.numel(), inertia, inertia.numel(), m.opt.iterations,
            *map(wp.to_torch, outputs), int(init)])

    def implicit(self, matrix, acc):
        import warp as wp

        d = self.d
        dt = wp.to_torch(self.m.opt.timestep)
        self.integrate(grid=(d.nworld, 1, 1), block=(32, 1, 1), args=[
            self.lookup, wp.to_torch(matrix), matrix.shape[1], wp.to_torch(d.efc.Ma), wp.to_torch(acc),
            dt, dt.numel(), wp.to_torch(d.qvel), wp.to_torch(d.qacc), wp.to_torch(d.qacc_warmstart)])
