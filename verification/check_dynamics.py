"""Differential checks on private, disposable copies of the simulated Adam states."""

import argparse
import json
import os
import warnings
from pathlib import Path
from unittest.mock import patch

import torch
import warp as wp
from mujoco_warp._src import constraint, derivative, forward, smooth

from check_newton import compare, make_env, randomize
from ura.bench import _small_step


def body_reductions(step):
    m, d = step.m, step.d
    randomize(d.xipos, d.ximat, d.xmat, d.xanchor, d.xaxis)
    compare(dict(com=d.subtree_com, cinert=d.cinert, cdof=d.cdof),
            lambda: smooth.com_pos(m, d), step.tree.com_pos)
    compare(dict(crb=d.crb), lambda: smooth.crb(m, d), step.tree.crb)
    randomize(d.cvel, d.cdof_dot, d.qvel, d.cacc, d.cfrc_int)
    randomize(d.qfrc_applied, d.xfrc_applied, d.qfrc_passive, d.qfrc_actuator)

    def reference():
        smooth.com_vel(m, d)
        smooth.rne(m, d)
        wp.launch(forward._qfrc_smooth(False), dim=(d.nworld, m.nv), inputs=[
            m.body_treeid, m.dof_bodyid, d.qfrc_applied, d.tree_awake, d.qfrc_bias, d.qfrc_passive, d.qfrc_actuator,
        ], outputs=[d.qfrc_smooth])
        forward.xfrc_accumulate(m, d, d.qfrc_smooth)

    def candidate():
        step.tree.rne()
        step.drive.fwd_acceleration()

    compare(dict(vel=d.cvel, rate=d.cdof_dot, acc=d.cacc, cfrc=d.cfrc_int,
                 bias=d.qfrc_bias, generalized=d.qfrc_smooth), reference, candidate)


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


def actuation(step, scale):
    m, d = step.m, step.d
    randomize(d.ctrl, d.qvel, d.qpos, d.M)
    wp.to_torch(d.ctrl).mul_(scale)

    def decoded():
        # Warp's atomic allocator can permute storage across warps. Compare each
        # actuator's actual (DOF, coefficient) and also require a bijective layout.
        rows = wp.to_torch(d.moment_rowadr).long()
        torch.testing.assert_close(rows.sort().values, torch.arange(25, device=rows.device).expand_as(rows))
        return [wp.to_torch(x).gather(1, rows) for x in (d.moment_colind, d.actuator_moment)]

    original = []

    def reference():
        smooth.crb(m, d)
        smooth.transmission(m, d)
        original.extend(decoded())
        forward.fwd_velocity(m, d)
        forward.fwd_actuation(m, d)
        derivative.deriv_smooth_vel(m, d, step.drive.matrix)

    keys = ("actuator_length", "actuator_velocity", "actuator_force", "moment_rownnz",
            "qfrc_actuator", "qfrc_spring",
            "qfrc_damper", "qfrc_gravcomp", "qfrc_passive")
    outputs = {key: getattr(d, key) for key in keys}
    outputs["mass"] = d.M
    outputs["implicit"] = step.drive.matrix
    compare(outputs, reference, step.drive.forces)
    for actual, expected in zip(decoded(), original, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def check_fallbacks(sim, device):
    """Mutate only metadata on disposable test data. No invalid GPU launch is allowed."""
    model, data = sim.wp_model, sim.wp_data
    cases = ((model.opt, "iterations", 0), (model.opt, "disableflags", 1),
             (model.opt, "cone", 1), (model.opt, "solver", 0),
             (model, "is_sparse", True), (model, "nC", 278), (model, "nq", 31),
             (data, "nworld", 3), (data, "njmax", 383),
             (model.block_dim, "contact_jac_tiled", 64),
             (model.block_dim, "linesearch_iterative", 64))
    for owner, key, value in cases:
        with patch.object(owner, key, value):
            assert not _small_step.compatible(model, data), key
    noncontiguous = torch.empty(data.nworld, 32, 384, device=device).transpose(1, 2)
    with patch.object(data.efc, "J", wp.from_torch(noncontiguous)):
        assert not _small_step.compatible(model, data)
    invalid_indices = wp.to_torch(model.M_mulm_madr).clone()
    invalid_indices[-1] = model.nC
    with patch.object(model, "M_mulm_madr", wp.from_torch(invalid_indices)):
        assert not _small_step.compatible(model, data)
    with patch.dict(os.environ, URA_SMALL_STEP="0"):
        assert _small_step.prepare(sim, device) is None
    with patch.object(wp, "__version__", "unvalidated"):
        assert _small_step.prepare(sim, device) is None
    with warnings.catch_warnings(record=True) as seen, patch.object(
            _small_step, "_compile", side_effect=RuntimeError("injected compile failure")):
        warnings.simplefilter("always")
        assert _small_step.prepare(sim, device) is None
        assert any("injected compile failure" in str(x.message) for x in seen)
    assert _small_step.compatible(model, data)
    return len(cases) + 5


def check(width):
    env = make_env(width)
    sim = env._sim_env.sim
    step = _small_step.prepare(sim, torch.device(env.device))
    assert step is not None
    fallbacks = check_fallbacks(sim, torch.device(env.device))
    for i in range(100):
        body_reductions(step)
        actuation(step, (0, 0.1, 100, 1000)[i % 4])
    for dim in (1, 3, 4, 6):
        for count in (0, 1, 5, 11, 17, 40, 112):
            contacts(step, dim, count)
    return dict(width=width, samples=100, fallbacks=fallbacks, drive_cases=100, contact_cases=28, atol=0, rtol=0)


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
