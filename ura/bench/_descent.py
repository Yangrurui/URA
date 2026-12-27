"""Finish one Newton step on the same block that computes the search direction."""

import warp as wp
from mujoco_warp._src import solver


@wp.kernel(enable_backward=False)
def _finish(
    h: wp.array3d[float], g: wp.array2d[float], changed: wp.array[int],
    g2: wp.array[float], improvement: wp.array[float], tolerance: wp.array[float],
    mean_inertia: wp.array[float], limit: int, search: wp.array2d[float],
    search2: wp.array[float], decrement: wp.array[float], niter: wp.array[int],
    active: wp.array[int], done: wp.array[bool],
):
    w, tid = wp.tid()
    if done[w]:
        return
    if changed[w] != 0:
        upper = wp.tile_load(h[w], shape=(31, 31))
        wp.tile_cholesky_inplace(upper, fill_mode="upper")
        rhs = wp.tile_load(g[w], shape=31)
        direction = wp.tile_cholesky_solve(upper, rhs, fill_mode="upper")
        norms = wp.tile_reduce(wp.add, wp.tile_map(solver.solve_search_sums, rhs, direction))[0]
        wp.tile_store(search[w], wp.tile_map(wp.mul, direction, -1.0))
        if tid == 0:
            search2[w] = norms[0]
            decrement[w] = norms[1]
    if tid != 0:
        return
    niter[w] += 1
    tol = tolerance[w % tolerance.shape[0]]
    inertia = mean_inertia[w % mean_inertia.shape[0]]
    small_cost = solver._rescale(31, inertia, improvement[w]) < tol
    small_grad = solver._rescale(31, inertia, wp.sqrt(g2[w])) < tol
    small_model = solver._rescale(31, inertia, 0.5 * decrement[w]) < tol
    if small_cost or small_grad or small_model or niter[w] == limit:
        done[w] = True
        wp.atomic_sub(active, 0, 1)


def prepare(m, d):
    size = m.block_dim.update_gradient_cholesky
    _finish.module.load(d.qacc.device, block_dim=size)

    def finish(ctx, active):
        wp.launch_tiled(_finish, dim=d.nworld, inputs=[
            ctx.h, ctx.grad, ctx.state_changed_count, ctx.grad_dot, ctx.improvement,
            m.opt.tolerance, m.stat.meaninertia, m.opt.iterations,
        ], outputs=[ctx.search, ctx.search_dot, ctx.newton_decrement, d.solver_niter, active, ctx.done],
            block_dim=size)

    return finish
