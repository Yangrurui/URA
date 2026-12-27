"""Private Adam simulator path for the validated MuJoCo-Warp CUDA graph layout."""

import os
import warnings
from functools import lru_cache

import torch

from ._body_tree import BodyTree


_MASS = r"""
__global__ void multiply_mass(const int *starts, const int *columns, const int *indices,
                              const float *mass, const float *x, bool *skip,
                              float *out, int *quadratic, int *changed, int stride, int init,
                              float *qacc, int *niter, bool *done, bool *exhausted, int *active,
                              const int *count, const float *jac, const float *aref, float *jx) {
    const int w = blockIdx.y, j = threadIdx.x;
    // M and J read the same vector. All rows use ordered 31-term products.
    if (blockIdx.x) {
        int k = 32*(blockIdx.x-1)+j;
        if (k>=count[w] || (!init && skip[w])) return;
        int r=w*384+k;
        float value=0.f;
        #pragma unroll
        for (int t=0;t<31;t++) value=fmaf(jac[32*r+t], x[31*w+t], value);
        jx[r]=init ? value-aref[r] : value;
        return;
    }
    if (j == 31) {
        if (init) {
            skip[w]=done[w]=exhausted[w]=false;
            niter[w]=0;
            if (!w) active[0]=gridDim.y;
        }
        quadratic[w] = 0;
        changed[w] = 0;
        return;
    }
    if (init) qacc[31*w+j]=x[31*w+j];
    else if (skip[w]) return;
    float value = 0.f;
    int begin = starts[j], end = starts[j+1];
    #pragma unroll
    for (int k=0; k<31; k++) {
        int t = begin + k;
        if (t < end)
            value = fmaf(mass[w*stride+indices[t]], x[31*w+columns[t]], value);
    }
    out[31*w+j] = value;
}
"""

_GRADIENT = r"""
// One warp rebuilds J^T f, the other blocks handle independent rows of H.
__global__ void update_gradient(
    const int *count, const float *jac, const float *force, const int *changed,
    const bool *done, float *qforce, const float *smooth, const float *ma,
    const float *alpha, float *grad, float *dot, float *decrement, float *scale, bool *skip,
    const int *ids, const int *num, const float *D, const int *state, float *h,
    const int *lookup, const float *mass, int stride, int quadratic, int init) {
    int w=blockIdx.y, j=threadIdx.x, row=int(blockIdx.x)-1;
    if (done[w]) {
        if (row<0 && !j) skip[w]=true;
        return;
    }
    int n=min(count[w],384), base=w*384;
    if (row>=0) {
        if (j>=31 || j<row) return;
        int ij=row*32+j, dest=w*1024+ij;
        if (init) {
            int mid=lookup[ij];
            float value=mid<0 ? 0.f : mass[w*stride+mid];
            for (int k=0;k<n;k+=16) {
                float tile=0.f;
                #pragma unroll
                for (int i=0;i<16;i++) {
                    int r=base+k+i;
                    if (k+i<n && state[r]==quadratic)
                        tile=fmaf(D[r]*jac[r*32+row],jac[r*32+j],tile);
                }
                value+=tile;
            }
            h[dest]=value;
            return;
        }
        float delta=0.f;
        for (int k=0;k<num[w];k++) {
            int r=base+ids[base+k];
            float a=jac[r*32+row], b=jac[r*32+j];
            // Warp rounds the product before addition in the incremental branch.
            if (a!=0.f && b!=0.f) delta+=__fmul_rn((state[r]==quadratic ? D[r] : -D[r])*a,b);
        }
        if (delta!=0.f) h[dest]+=delta;
        return;
    }
    if (!init && !changed[w]) {
        if (!j) {
            float s=scale[w], next=s-alpha[w], ratio=s==0.f ? 0.f : next/s;
            float square=ratio*ratio;
            scale[w]=next;
            dot[w]*=square;
            decrement[w]*=square;
            skip[w]=true;
        }
        return;
    }
    // The last lane resets the norm before the other lanes accumulate.
    if (j==31) {
        skip[w]=false;
        dot[w]=0.f;
        decrement[w]=0.f;
        scale[w]=1.f;
    }
    __syncwarp();
    if (j==31) return;
    float value=0.f;
    #pragma unroll 16
    for (int k=0;k<n;k++) {
        int r=base+k;
        value=fmaf(jac[r*32+j],force[r],value);
    }
    int idx=w*31+j;
    qforce[idx]=value;
    float g=ma[idx]-smooth[idx]-value;
    grad[w*32+j]=g;
    atomicAdd(dot+w,g*g);
}
"""


@lru_cache(maxsize=4)
def _compile(device):
    with torch.cuda.device(device):
        return (torch.cuda._compile_kernel(_MASS, "multiply_mass"),
                torch.cuda._compile_kernel(_GRADIENT, "update_gradient"))


def compatible(m, d):
    from mujoco_warp._src import types

    n = d.nworld
    return (
        n in (1, 2) and m.nv == 31 and m.nv_pad == 32 and not m.is_sparse
        and d.njmax == 384 and d.efc.J.shape == (n, 384, 32) and d.efc.force.shape == (n, 384)
        and m.opt.integrator == types.IntegratorType.IMPLICITFAST
        and m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.PYRAMIDAL
        and not m.opt.enableflags and not m.opt.disableflags
        and m.opt.graph_conditional and m.opt.iterations > 0
        and m.nbody == 28 and m.njnt == 26 and m.nu == 25 and not m.na
        and not m.ntendon and not m.nflex and not m.has_fluid
    )


def prepare(sim, device):
    from ura.model._bf16 import supported

    if not supported(device) or os.environ.get("URA_SMALL_STEP", "0") != "1":
        return None
    import mujoco_warp as mjw
    import warp as wp

    if mjw.__version__ != "3.11.0" or wp.__version__ != "1.16.0":
        return None
    m, d = sim.wp_model, sim.wp_data
    if not compatible(m, d):
        return None
    try:
        return AdamStep(m, d, _compile(device))
    except (RuntimeError, OSError) as exc:
        warnings.warn(f"Small-world kernels unavailable, using MuJoCo-Warp: {exc}", RuntimeWarning, stacklevel=2)
        return None


def _tensor(x):
    import warp as wp

    return wp.to_torch(x)


def launch(op, grid, arrays, *extra):
    op(grid=grid, block=(32, 1, 1), args=[*map(_tensor, arrays), *extra])


class AdamStep:
    """Capture only. The Warp stream must be the same as the current PyTorch stream."""

    def __init__(self, model, data, kernels):
        import warp as wp
        from mujoco_warp._src import solver, types
        from ._contact import Contacts

        self.m, self.d = model, data
        self.tree = BodyTree(model, data)
        self.contacts = Contacts(model, data)
        self.mass, self.update = kernels
        # The generic simulator normally compiles only the variant with in-line Jv.
        opt = model.opt
        line = solver._linesearch_iterative_kernel(opt.ls_iterations, opt.cone, False, False, True)
        line.module.load(data.qacc.device, block_dim=model.block_dim.linesearch_iterative)
        self.quadratic = types.ConstraintState.QUADRATIC.value
        self.ctx = solver._create_solver_context(model, data)
        self.active = wp.empty((1,), dtype=int, device=data.qacc.device)
        # M is lower-triangular CSR. Cholesky consumes its transpose in the upper triangle.
        col = wp.to_torch(model.M_colind)
        self.lookup = col.new_full((1024,), -1)
        self.lookup[32 * col + wp.to_torch(model.M_hinit_i)] = torch.arange(
            col.numel(), dtype=col.dtype, device=col.device)

    def multiply(self, ctx, init=False):
        m, d = self.m, self.d
        vector, result = (d.qacc_warmstart, d.efc.Ma) if init else (ctx.search, ctx.mv)
        launch(self.mass, (13, d.nworld, 1), (m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr,
               d.M, vector, ctx.search_unchanged, result, ctx.quad_changed_count, ctx.state_changed_count),
               d.M.shape[1], int(init), *map(_tensor, (
                   d.qacc, d.solver_niter, ctx.done, ctx.ls_exhausted, self.active,
                   d.nefc, d.efc.J, d.efc.aref, ctx.Jaref if init else ctx.jv)))

    def gradient(self, ctx, init=False):
        d = self.d
        launch(self.update, (32, d.nworld, 1), (
            d.nefc, d.efc.J, d.efc.force, ctx.state_changed_count, ctx.done, d.qfrc_constraint,
            d.qfrc_smooth, d.efc.Ma, ctx.alpha, ctx.grad, ctx.grad_dot, ctx.newton_decrement,
            ctx.grad_scale, ctx.search_unchanged, ctx.quad_changed_ids, ctx.quad_changed_count,
            d.efc.D, d.efc.state, ctx.h,
        ), self.lookup, _tensor(d.M), d.M.shape[1], self.quadratic, int(init))

    def constraints(self, ctx, init):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        wp.launch(solver._update_constraint_efc(not init), dim=(d.nworld, d.njmax), inputs=[
            m.opt.impratio_invsqrt, d.ne, d.nf, d.nefc, d.contact.friction, d.contact.dim, d.contact.efc_address,
            d.efc.type, d.efc.id, d.efc.D, d.efc.frictionloss, d.nacon, ctx.Jaref, ctx.ls_exhausted, ctx.done,
        ], outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])
        self.gradient(ctx, init)
        solver._cholesky_factorize_solve(m, d, ctx, skip_unchanged=not init, skip_noflip=not init)

    def iteration(self, ctx):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        self.multiply(ctx)
        solver._linesearch_iterative(m, d, ctx, fuse_jv=False)
        self.constraints(ctx, init=False)
        wp.launch(solver._solve_done, dim=d.nworld, inputs=[
            m.nv, m.opt.tolerance, m.opt.iterations, m.stat.meaninertia, ctx.grad_dot,
            ctx.newton_decrement, ctx.improvement, ctx.done,
        ], outputs=[d.solver_niter, self.active, ctx.done])

    def solve(self):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        ctx = self.ctx
        self.multiply(ctx, init=True)
        self.constraints(ctx, init=True)
        wp.capture_while(self.active, while_body=self.iteration, ctx=ctx)
        wp.launch(solver._qfrc_constraint_from_grad, dim=(d.nworld, m.nv),
                  inputs=[d.qfrc_smooth, d.efc.Ma, ctx.grad, ctx.grad_scale], outputs=[d.qfrc_constraint])

    def step(self):
        import warp as wp
        from mujoco_warp._src import forward, smooth

        m, d = self.m, self.d
        smooth.kinematics(m, d)
        self.tree.com_pos()
        smooth.camlight(m, d)
        self.tree.crb()
        if m.opt.run_collision_detection:
            forward.collision_driver.collision(m, d)
        self.contacts.assemble()
        smooth.transmission(m, d)
        d.sensordata.zero_()
        d.energy.zero_()
        wp.launch(forward._actuator_velocity, dim=(d.nworld, m.nu), inputs=[
            d.qvel, d.moment_rownnz, d.moment_rowadr, d.moment_colind, d.actuator_moment],
            outputs=[d.actuator_velocity], block_dim=m.block_dim.actuator_velocity)
        smooth.com_vel(m, d)
        forward.passive.passive(m, d)
        self.tree.rne()
        forward.fwd_actuation(m, d)
        forward.fwd_acceleration(m, d, factorize=True)
        self.solve()
        forward.implicit(m, d)
