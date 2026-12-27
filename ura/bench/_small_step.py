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


def _mass_layout(m):
    """Check gather bounds, row length and the symmetry map used by the unrolled products."""
    import warp as wp

    arrays = (m.M_hinit_i, m.M_colind, m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr)
    if not all(x.is_contiguous and x.dtype == wp.int32 and x.ndim == 1 for x in arrays):
        return False
    row, col, starts, columns, indices = (x.numpy().tolist() for x in arrays)
    if not (len(row) == len(col) == 279 and len(starts) == 32 and starts[0] == 0
            and starts[-1] == len(columns) == len(indices) == 527):
        return False
    lower = list(zip(row, col, strict=True))
    if len(set(lower)) != len(lower) or not all(0 <= j <= i < 31 for i, j in lower):
        return False
    for i in range(31):
        a, b = starts[i:i+2]
        if not 1 <= b - a <= 31 or len(set(columns[a:b])) != b - a:
            return False
        for k in range(a, b):
            j, slot = columns[k], indices[k]
            if not 0 <= slot < len(lower) or lower[slot] != (max(i, j), min(i, j)):
                return False
    return True


def _layout(m, d):
    import warp as wp
    from mujoco_warp._src import types

    n, e = d.nworld, d.efc
    blocks = m.block_dim
    if (n not in (1, 2) or d.njmax != 384 or m.nC != 279 or types.TILE_SIZE_JTDAJ_DENSE != 16
            or blocks.contact_jac_tiled != 32 or blocks.linesearch_iterative != 32
            or blocks.update_gradient_cholesky != 64 or blocks.cholesky_factorize_solve != 32
            or len(m.M_tiles) != 1 or m.M_tiles[0].size != 31 or m.M_tiles[0].elemid.size != 961):
        return False
    arrays = (
        (wp.float32, (n, 384, 32), (e.J,)),
        (wp.float32, (n, 384), (e.force, e.D, e.aref)),
        (wp.int32, (n, 384), (e.state,)),
        (wp.int32, (n,), (d.nefc, d.solver_niter)),
        (wp.float32, (n, 279), (d.M,)),
        (wp.float32, (n, 31), (d.qvel, d.qacc, d.qacc_warmstart, d.qfrc_constraint, d.qfrc_smooth, e.Ma)),
    )
    if not all(x.is_contiguous and x.dtype == dtype and x.shape == shape
               for dtype, shape, fields in arrays for x in fields):
        return False
    if not all(x.is_contiguous and x.dtype == wp.float32 and x.ndim == 1 and x.size
               for x in (m.stat.meaninertia, m.opt.tolerance, m.opt.timestep)):
        return False
    return _mass_layout(m)


def compatible(m, d):
    from mujoco_warp._src import types
    from . import _drive, _spatial

    return (
        m.nq == 32 and m.nv == 31 and m.nv_pad == 32 and not m.is_sparse
        and m.opt.integrator == types.IntegratorType.IMPLICITFAST
        and m.opt.solver == types.SolverType.NEWTON and m.opt.cone == types.ConeType.PYRAMIDAL
        and not m.opt.enableflags and not m.opt.disableflags
        and m.opt.graph_conditional and m.opt.iterations > 0
        and m.nbody == 28 and m.njnt == 26 and m.nu == 25 and not m.na
        and not m.ntendon and not m.nflex and not m.has_fluid and _drive.supported(m, d)
        and _spatial.supported(m) and _layout(m, d)
    )


def prepare(sim, device):
    from ura.model._bf16 import supported

    if not supported(device) or os.environ.get("URA_SMALL_STEP", "1") != "1":
        return None
    import mujoco_warp as mjw
    import warp as wp

    if mjw.__version__ != "3.11.0" or wp.__version__ != "1.16.0":
        return None
    m, d = sim.wp_model, sim.wp_data
    try:
        if not compatible(m, d):
            return None
        return AdamStep(m, d, _compile(device))
    except (AttributeError, ImportError, RuntimeError, OSError, ValueError) as exc:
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
        from ._drive import Drive
        from . import _descent

        self.m, self.d = model, data
        self.tree = BodyTree(model, data)
        self.contacts = Contacts(model, data)
        self.factors = _descent.Factors(model, data)
        self.drive = Drive(model, data, self.factors)
        self.mass, self.update = kernels
        # Measured crossover for one and two worlds. The convergence masks
        # also protect the straight-line prefix if every world finishes early.
        self.prefix = min(model.opt.iterations, {1: 2, 2: 3}[data.nworld])
        # The generic simulator normally compiles only the variant with in-line Jv.
        opt = model.opt
        line = solver._linesearch_iterative_kernel(opt.ls_iterations, opt.cone, False, False, True)
        line.module.load(data.qacc.device, block_dim=model.block_dim.linesearch_iterative)
        self.quadratic = types.ConstraintState.QUADRATIC.value
        self.ctx = solver._create_solver_context(model, data)
        self.active = wp.empty((1,), dtype=int, device=data.qacc.device)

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
        ), self.factors.lookup, _tensor(d.M), d.M.shape[1], self.quadratic, int(init))

    def constraints(self, ctx, init):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        wp.launch(solver._update_constraint_efc(not init), dim=(d.nworld, d.njmax), inputs=[
            m.opt.impratio_invsqrt, d.ne, d.nf, d.nefc, d.contact.friction, d.contact.dim, d.contact.efc_address,
            d.efc.type, d.efc.id, d.efc.D, d.efc.frictionloss, d.nacon, ctx.Jaref, ctx.ls_exhausted, ctx.done,
        ], outputs=[d.efc.force, d.efc.state, ctx.quad_changed_ids, ctx.quad_changed_count, ctx.state_changed_count])
        self.gradient(ctx, init)

    def iteration(self, ctx):
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        self.multiply(ctx)
        solver._linesearch_iterative(m, d, ctx, fuse_jv=False)
        self.constraints(ctx, init=False)
        self.factors.solve(ctx, self.active, init=False)

    def solve(self):
        import warp as wp
        from mujoco_warp._src import solver

        m, d = self.m, self.d
        ctx = self.ctx
        self.multiply(ctx, init=True)
        self.constraints(ctx, init=True)
        self.factors.solve(ctx, self.active, init=True)
        for _ in range(self.prefix):
            self.iteration(ctx)
        wp.capture_while(self.active, while_body=self.iteration, ctx=ctx)
        wp.launch(solver._qfrc_constraint_from_grad, dim=(d.nworld, m.nv),
                  inputs=[d.qfrc_smooth, d.efc.Ma, ctx.grad, ctx.grad_scale], outputs=[d.qfrc_constraint])

    def step(self):
        from mujoco_warp._src import forward, smooth

        m, d = self.m, self.d
        smooth.kinematics(m, d)
        self.tree.com_pos()
        smooth.camlight(m, d)
        self.tree.crb()
        if m.opt.run_collision_detection:
            forward.collision_driver.collision(m, d)
        self.contacts.assemble()
        self.drive.forces()
        d.sensordata.zero_()
        d.energy.zero_()
        self.tree.rne()
        self.drive.fwd_acceleration()
        self.solve()
        self.drive.implicit()
