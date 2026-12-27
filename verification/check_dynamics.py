"""Differential checks on private, disposable copies of the simulated Adam states."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp
from mujoco_warp._src import smooth

from check_newton import compare, make_env, randomize
from ura.bench import _small_step


def body_reductions(step):
    m, d = step.m, step.d
    randomize(d.xipos, d.ximat, d.xmat, d.xanchor, d.xaxis)
    compare(dict(com=d.subtree_com, cinert=d.cinert, cdof=d.cdof),
            lambda: smooth.com_pos(m, d), step.tree.com_pos)
    compare(dict(crb=d.crb, mass=d.M), lambda: smooth.crb(m, d), step.tree.crb)
    randomize(d.cvel, d.cdof_dot, d.qvel)
    compare(dict(cfrc=d.cfrc_int, bias=d.qfrc_bias),
            lambda: smooth.rne(m, d), step.tree.rne)


def check(width):
    env = make_env(width)
    sim = env._sim_env.sim
    step = _small_step.prepare(sim, torch.device(env.device))
    assert step is not None
    for _ in range(100):
        body_reductions(step)
    return dict(width=width, samples=100, atol=0, rtol=0)


@torch.no_grad()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    wp.init()
    torch.manual_seed(47)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        results = [check(n) for n in (1, 2)]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    run()
