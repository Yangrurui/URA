"""Compare small-world primitives against the installed MuJoCo-Warp kernels."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp
from mujoco_warp._src import forward, smooth, solver, support, types

from ura.bench import _small_step
from ura.bench.clips import get_suite_clips
from ura.bench.mismatch_env import BlackBoxTargetEnv


def make_env(width):
    clips = [x for x in get_suite_clips("all_20") if x.clip_id == "dance1_subj2_peak20s"]
    env = BlackBoxTargetEnv(clips, "suite_a_worn", width)
    env.reset()
    return env


def randomize(*arrays):
    for x in arrays:
        wp.to_torch(x).normal_()


def compare(outputs, reference, candidate):
    tensors = {name: wp.to_torch(x) for name, x in outputs.items()}
    initial = {name: x.clone() for name, x in tensors.items()}
    reference()
    expected = {name: x.clone() for name, x in tensors.items()}
    for name, x in tensors.items():
        x.copy_(initial[name])
    candidate()
    for name, x in tensors.items():
        y = expected[name]
        if name == "h":
            x, y = (v[:, :31, :31].triu() for v in (x, y))
        # Warp uses atomic_add for grad_dot. The world boundary splits a warp.
        rtol = 2e-6 if name == "grad_dot" else 0
        torch.testing.assert_close(x, y, rtol=rtol, atol=0, msg=lambda msg: f"{name} {msg}")


def products(step, ctx):
    m, d = step.m, step.d

    def mass():
        support.mul_m(m, d, ctx.mv, ctx.search, skip=ctx.search_unchanged)
        e = d.efc
        wp.launch(solver._linesearch_jv_fused_kernel(False, m.nv, 50, False), dim=(d.nworld, d.njmax, 1),
                  inputs=[d.nefc, e.J_rownnz, e.J_rowadr, e.J_colind, e.J, d.dof_cdof, ctx.search, ctx.search_unchanged],
                  outputs=[ctx.jv])
        ctx.quad_changed_count.zero_()
        ctx.state_changed_count.zero_()

    randomize(d.M, ctx.search, ctx.mv, ctx.jv, d.efc.J, d.efc.force, d.qfrc_constraint)
    ctx.state_changed_count.fill_(42)
    ctx.quad_changed_count.fill_(15)
    compare(dict(mv=ctx.mv, jv=ctx.jv, changed=ctx.state_changed_count, quadratic=ctx.quad_changed_count),
            mass, lambda: step.multiply(ctx))
    wp.to_torch(ctx.state_changed_count).random_(0, 4)
    randomize(d.efc.D, d.efc.Ma, d.qfrc_smooth, ctx.h, ctx.grad, ctx.alpha, ctx.grad_scale,
              ctx.grad_dot, ctx.newton_decrement)
    wp.to_torch(d.efc.state).random_(0, 5)
    wp.to_torch(ctx.quad_changed_ids).random_(0, d.njmax)
    wp.to_torch(ctx.quad_changed_count).random_(0, 15)
    wp.to_torch(ctx.quad_changed_count).masked_fill_(wp.to_torch(ctx.done), 0)
    gradients(step, ctx, False)
    ctx.done.zero_()
    gradients(step, ctx, True)
    randomize(d.qacc_warmstart, d.efc.aref, ctx.Jaref)
    warmstart(step, ctx)


def warmstart(step, ctx):
    m, d = step.m, step.d
    e = d.efc

    def reference():
        wp.copy(d.qacc, d.qacc_warmstart)
        wp.launch(solver._solve_init_jaref_kernel(False, m.nv, 50, False), dim=(d.nworld, d.njmax, 1),
                  inputs=[d.nefc, d.qacc, e.J_rownnz, e.J_rowadr, e.J_colind, e.J, e.aref, d.dof_cdof],
                  outputs=[ctx.Jaref])
        support.mul_m(m, d, e.Ma, d.qacc)
        for x in (ctx.done, ctx.ls_exhausted, ctx.search_unchanged, d.solver_niter):
            x.zero_()
        step.active.fill_(d.nworld)

    ctx.done.fill_(True)
    ctx.ls_exhausted.fill_(True)
    d.solver_niter.fill_(100)
    step.active.zero_()
    compare(dict(acc=d.qacc, ma=e.Ma, Jaref=ctx.Jaref, active=step.active, niter=d.solver_niter,
                 done=ctx.done, exhausted=ctx.ls_exhausted, skip=ctx.search_unchanged),
            reference, lambda: step.multiply(ctx, init=True))


def gradients(step, ctx, init):
    m, d = step.m, step.d
    e = d.efc

    def reference():
        wp.launch(solver._update_constraint_init_qfrc_constraint_dense(not init), dim=(d.nworld, m.nv),
                  inputs=[d.nefc, e.J, e.force, d.njmax, ctx.state_changed_count, ctx.done],
                  outputs=[d.qfrc_constraint])
        wp.launch(solver._update_gradient_zero_grad_dot(not init), dim=d.nworld,
                  inputs=[ctx.state_changed_count, ctx.alpha, ctx.done],
                  outputs=[ctx.grad_dot, ctx.newton_decrement, ctx.grad_scale, ctx.search_unchanged])
        wp.launch(solver._update_gradient_grad(not init), dim=(d.nworld, m.nv),
                  inputs=[d.qfrc_smooth, d.qfrc_constraint, e.Ma, ctx.state_changed_count, ctx.done],
                  outputs=[ctx.grad, ctx.grad_dot])
        if init:
            wp.launch_tiled(solver._update_gradient_JTDAJ_dense_tiled(
                m.nv_pad, types.TILE_SIZE_JTDAJ_DENSE, d.njmax, m.M_colind.shape[0]), dim=d.nworld,
                inputs=[m.M_colind, m.M_hinit_i, d.nefc, d.M, e.J, e.D, e.state, ctx.done],
                outputs=[ctx.h], block_dim=m.block_dim.update_gradient_JTDAJ_dense)
        else:
            wp.launch(solver._update_gradient_h_incremental, dim=(d.nworld, m.nv * (m.nv + 1) // 2),
                      inputs=[e.J, e.D, e.state, ctx.quad_changed_ids, ctx.quad_changed_count], outputs=[ctx.h])

    compare(dict(qforce=d.qfrc_constraint, grad=ctx.grad, scale=ctx.grad_scale, grad_dot=ctx.grad_dot,
                 decrement=ctx.newton_decrement, skip=ctx.search_unchanged, h=ctx.h),
            reference, lambda: step.gradient(ctx, init))


def newton_direction(step, ctx, iteration, init):
    m, d = step.m, step.d
    h = wp.to_torch(ctx.h)
    device = h.device
    a = torch.randn(d.nworld, 31, 31, device=device)
    h.fill_(float("nan"))
    shift = (0.001, 0.05, 1.0, 80.0)[iteration % 4]
    h[:, :31, :31].copy_((a @ a.mT + shift * torch.eye(31, device=device)).triu())
    randomize(ctx.grad, ctx.search, ctx.search_dot, ctx.newton_decrement, ctx.grad_dot)
    wp.to_torch(ctx.grad_dot).abs_()
    ctx.improvement.fill_(0.0 if iteration % 3 == 0 else 1.0)
    ids = torch.arange(d.nworld, device=device) + iteration
    wp.to_torch(ctx.done).copy_(ids % 7 == 1)
    wp.to_torch(ctx.state_changed_count).copy_(ids % 3)
    step.active.fill_(d.nworld)
    d.solver_niter.fill_(m.opt.iterations - 1 if iteration % 5 == 0 else 0)

    def reference():
        solver._cholesky_factorize_solve(m, d, ctx, skip_noflip=not init)
        if init:
            return
        wp.launch(solver._solve_done, dim=d.nworld, inputs=[
            m.nv, m.opt.tolerance, m.opt.iterations, m.stat.meaninertia, ctx.grad_dot, ctx.newton_decrement,
            ctx.improvement, ctx.done], outputs=[d.solver_niter, step.active, ctx.done])

    compare(dict(direction=ctx.search, norm=ctx.search_dot, predicted=ctx.newton_decrement, done=ctx.done,
                 active=step.active, iterations=d.solver_niter),
            reference, lambda: step.factors.solve(ctx, step.active, init))


def implicit_direction(step, iteration):
    m, d = step.m, step.d
    randomize(d.efc.Ma, d.qpos, d.qvel, d.qacc, d.qacc_warmstart)
    matrix = step.drive.matrix
    mass = wp.to_torch(matrix)
    mass.uniform_(-0.02, 0.02)
    # Strict diagonal dominance makes the synthetic sparse systems positive definite.
    mass[:, wp.to_torch(m.M_colind) == wp.to_torch(m.M_hinit_i)] += 1.0
    mass.mul_(10.0 ** (iteration % 9 - 4))
    acc = step.drive.acc

    def reference():
        smooth.factor_solve_i(m, d, matrix, d.qLD, d.qLDiagInv, acc, d.efc.Ma)
        forward._advance(m, d, acc)

    compare(dict(implicit_acc=acc, vel=d.qvel, pos=d.qpos, warm=d.qacc_warmstart,
                 time=d.time, overflow=d.overflow), reference, step.drive.implicit)


def check(width):
    env = make_env(width)
    sim = env._sim_env.sim
    step = _small_step.prepare(sim, torch.device(env.device))
    assert step is not None and env._skip_unused_sensors()
    m, d = step.m, step.d
    ctx = solver._create_solver_context(m, d)
    counts = [0, 1, 15, 16, 17, 31, 32, 33, 49, 100, 154, 383, 384, 385]
    for i in range(8 * len(counts)):
        for w in range(width):
            wp.to_torch(d.nefc)[w] = counts[(i + w) % len(counts)]
            wp.to_torch(ctx.search_unchanged)[w] = ((i // len(counts) + w) % 2 == 0)
            wp.to_torch(ctx.done)[w] = ((i // len(counts) + w) % 4 == 0)
        products(step, ctx)
        newton_direction(step, ctx, i, init=True)
        newton_direction(step, ctx, i, init=False)
        implicit_direction(step, i)
    return dict(worlds=width, constraint_counts=counts, cases=8 * len(counts),
                directions=16 * len(counts), implicit=8 * len(counts), atol=0, rtol=0, grad_dot_rtol=2e-6)


@torch.no_grad()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    wp.init()
    with torch.cuda.stream(torch.cuda.Stream()), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        results = [check(n) for n in (1, 2)]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    run()
