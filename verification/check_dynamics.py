"""Differential checks on private, disposable copies of the simulated Adam states."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp
from mujoco_warp._src import constraint, smooth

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


def reference_contacts(m, d):
    c, e = d.contact, d.efc
    frame = wp.array(ptr=c.frame.ptr, dtype=wp.vec3, shape=(d.naconmax, 3), device=c.frame.device, copy=False)
    friction = wp.array(ptr=c.friction.ptr, dtype=float, shape=(d.naconmax, 5), device=c.friction.device, copy=False)
    e.Jqvel.zero_()
    wp.launch_tiled(constraint._efc_contact_jac_dense(32, m.opt.cone), dim=(d.nworld, 1), inputs=[
        m.body_rootid, m.geom_bodyid, m.body_isdofancestor, d.ne, d.nf, d.nl, d.nefc, d.qvel, d.subtree_com,
        d.cdof, c.efc_address, e.id, d.njmax, m.nv_pad, c.dim, c.geom, c.pos, frame, friction,
    ], outputs=[e.J, e.Jqvel], block_dim=32)


def contacts(step, dim, count):
    m, d = step.m, step.d
    c, e = d.contact, d.efc
    per = 1 if dim == 1 else 2 * (dim - 1)
    n = min(count, d.naconmax // d.nworld)
    offset = 25
    d.ne.zero_()
    d.nl.zero_()
    d.nf.fill_(offset)
    d.nefc.fill_(offset + n * per)
    c.dim.fill_(dim)
    wp.to_torch(c.geom).random_(0, m.ngeom)
    device = wp.to_torch(e.id).device
    rows = torch.arange(n, device=device)
    for w in range(d.nworld):
        wp.to_torch(c.efc_address)[w*n:(w+1)*n, 0] = offset + rows * per
        wp.to_torch(e.id)[w, offset:offset+n*per] = (w*n + rows.repeat_interleave(per))[:d.njmax-offset]
    randomize(c.frame, c.friction, c.pos, d.cdof, d.qvel, e.J)
    compare(dict(jac=e.J, jv=e.Jqvel), lambda: reference_contacts(m, d), step.contacts.jacobian)


def check(width):
    env = make_env(width)
    sim = env._sim_env.sim
    step = _small_step.prepare(sim, torch.device(env.device))
    assert step is not None
    for _ in range(100):
        body_reductions(step)
    for dim in (1, 3, 4, 6):
        for count in (0, 1, 5, 11, 17, 40, 112):
            contacts(step, dim, count)
    return dict(width=width, samples=100, contact_cases=28, atol=0, rtol=0)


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
