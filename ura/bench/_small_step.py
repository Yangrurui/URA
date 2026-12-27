"""Private Adam simulator path for the validated MuJoCo-Warp CUDA graph layout."""

import os
import warnings
from functools import lru_cache

import torch


_MASS = r"""
__global__ void multiply_mass(const int *starts, const int *columns, const int *indices,
                              const float *mass, const float *x, const bool *skip,
                              float *out, int *quadratic, int *changed, int stride) {
    const int w = blockIdx.x, j = threadIdx.x;
    if (j == 31) {
        quadratic[w] = 0;
        changed[w] = 0;
        return;
    }
    if (skip[w]) return;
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

_FORCE = r"""
__global__ void constraint_force(const int *count, const float *jac, const float *force,
                                  const int *changed, const bool *done, float *qforce) {
    int w=blockIdx.x, j=threadIdx.x;
    if (done[w] || !changed[w] || j == 31) return;
    int n=min(count[w],384);
    float value=0.f;
    #pragma unroll 16
    for (int k=0;k<n;k++) {
        int r=w*384+k;
        value=fmaf(jac[r*32+j],force[r],value);
    }
    qforce[w*31+j]=value;
}
"""


@lru_cache(maxsize=4)
def _compile(device):
    with torch.cuda.device(device):
        return (torch.cuda._compile_kernel(_MASS, "multiply_mass"),
                torch.cuda._compile_kernel(_FORCE, "constraint_force"))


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


def launch(op, worlds, arrays, *extra):
    import warp as wp

    op(grid=(worlds, 1, 1), block=(32, 1, 1), args=[*(wp.to_torch(x) for x in arrays), *extra])


class AdamStep:
    """Capture only. The Warp stream must be the same as the current PyTorch stream."""

    def __init__(self, model, data, kernels):
        self.m, self.d = model, data
        self.mass, self.force = kernels

    def multiply(self, ctx):
        m, d = self.m, self.d
        launch(self.mass, d.nworld, (m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr,
                                   d.M, ctx.search, ctx.search_unchanged, ctx.mv,
                                   ctx.quad_changed_count, ctx.state_changed_count), d.M.shape[1])

    def forces(self, ctx):
        d = self.d
        launch(self.force, d.nworld, (d.nefc, d.efc.J, d.efc.force, ctx.state_changed_count, ctx.done, d.qfrc_constraint))

    def iteration(self, ctx, active):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        self.multiply(ctx)
        solver._linesearch_iterative(m, d, ctx, fuse_jv=True)
        wp.launch(solver._update_constraint_efc(True), dim=(d.nworld, d.njmax), inputs=[
            m.opt.impratio_invsqrt, d.ne, d.nf, d.nefc, d.contact.friction, d.contact.dim, d.contact.efc_address,
            d.efc.type, d.efc.id, d.efc.D, d.efc.frictionloss, d.nacon, ctx.Jaref, ctx.ls_exhausted, ctx.done,
        ], outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])
        self.forces(ctx)
        solver._update_gradient_incremental(m, d, ctx, stable_fast=True)
        wp.launch(solver._solve_done, dim=d.nworld, inputs=[
            m.nv, m.opt.tolerance, m.opt.iterations, m.stat.meaninertia, ctx.grad_dot,
            ctx.newton_decrement, ctx.improvement, ctx.done,
        ], outputs=[d.solver_niter, active, ctx.done])

    def solve(self):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        ctx = solver._create_solver_context(m, d)
        wp.copy(d.qacc, d.qacc_warmstart)
        solver.init_context(m, d, ctx)
        ctx.search_unchanged.zero_()
        active = wp.full((1,), d.nworld, dtype=int)
        wp.capture_while(active, while_body=self.iteration, ctx=ctx, active=active)
        wp.launch(solver._qfrc_constraint_from_grad, dim=(d.nworld, m.nv),
                  inputs=[d.qfrc_smooth, d.efc.Ma, ctx.grad, ctx.grad_scale], outputs=[d.qfrc_constraint])

    def step(self):
        from mujoco_warp._src import forward

        m, d = self.m, self.d
        forward.fwd_position(m, d, factorize=False)
        d.sensordata.zero_()
        d.energy.zero_()
        forward.fwd_velocity(m, d)
        forward.fwd_actuation(m, d)
        forward.fwd_acceleration(m, d, factorize=True)
        self.solve()
        forward.implicit(m, d)
