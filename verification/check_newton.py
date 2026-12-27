"""Compare small-world primitives against the installed MuJoCo-Warp kernels."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp
from mujoco_warp._src import solver, support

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
        torch.testing.assert_close(x, expected[name], rtol=0, atol=0, msg=lambda msg: f"{name} {msg}")


def products(step, ctx):
    m, d = step.m, step.d

    def mass():
        support.mul_m(m, d, ctx.mv, ctx.search, skip=ctx.search_unchanged)
        ctx.quad_changed_count.zero_()
        ctx.state_changed_count.zero_()

    def force():
        wp.launch(solver._update_constraint_init_qfrc_constraint_dense(True), dim=(d.nworld, m.nv),
                  inputs=[d.nefc, d.efc.J, d.efc.force, d.njmax, ctx.state_changed_count, ctx.done],
                  outputs=[d.qfrc_constraint])

    randomize(d.M, ctx.search, ctx.mv, d.efc.J, d.efc.force, d.qfrc_constraint)
    ctx.state_changed_count.fill_(42)
    ctx.quad_changed_count.fill_(15)
    compare(dict(mv=ctx.mv, changed=ctx.state_changed_count, quadratic=ctx.quad_changed_count),
            mass, lambda: step.multiply(ctx))
    wp.to_torch(ctx.state_changed_count).random_(0, 4)
    compare(dict(qforce=d.qfrc_constraint), force, lambda: step.forces(ctx))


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
    return dict(worlds=width, constraint_counts=counts, cases=8 * len(counts), atol=0, rtol=0)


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
