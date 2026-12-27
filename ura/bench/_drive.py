"""Direct unit-gear hinge drives with linear joint damping, including implicit damping."""

import torch
import warp as wp
from mujoco_warp._src import forward, math, types


def supported(m, d):
    """Only the fixed-gain, one-motor-per-hinge transmission has this structure."""
    if m.nhistory or d.actuator_moment.shape != (d.nworld, 25):
        return False
    zeros = (m.actuator_trntype, m.actuator_gaintype, m.actuator_biastype, m.actuator_dyntype,
             m.body_gravcomp, m.jnt_stiffness, m.jnt_stiffnesspoly, m.dof_dampingpoly)
    if any(wp.to_torch(x).count_nonzero().item() for x in zeros):
        return False
    ids = wp.to_torch(m.actuator_trnid)[:, 0]
    return (
        sorted(ids.tolist()) == list(range(1, 26))
        and wp.to_torch(m.jnt_type).tolist() == [0] + [3] * 25
        and wp.to_torch(m.actuator_ctrllimited).all().item()
        and wp.to_torch(m.actuator_forcelimited).all().item()
        and wp.to_torch(m.jnt_actfrclimited)[1:].all().item()
        and wp.to_torch(m.actuator_gainprm)[..., 0].eq(1).all().item()
        and wp.to_torch(m.actuator_gear)[..., 0].eq(1).all().item()
        and wp.to_torch(m.dof_damping)[:, :6].count_nonzero().item() == 0
    )


@wp.func
def _limit(value: float, bounds: wp.vec2):
    return wp.clamp(value, bounds[0], bounds[1])


@wp.kernel(enable_backward=False)
def _drive(
    motor: wp.array[int], control_range: wp.array2d[wp.vec2], motor_range: wp.array2d[wp.vec2],
    joint_range: wp.array2d[wp.vec2], damping: wp.array2d[float], dt: wp.array[float],
    row: wp.array[int], col: wp.array[int], bodies: wp.array[int], armature: wp.array2d[float],
    cdof: wp.array2d[wp.spatial_vector], crb: wp.array2d[types.vec10],
    ctrl: wp.array2d[float], qpos: wp.array2d[float], qvel: wp.array2d[float],
    length: wp.array2d[float], velocity: wp.array2d[float], force: wp.array2d[float],
    moment: wp.array2d[float], rowadr: wp.array2d[int], rownnz: wp.array2d[int], colind: wp.array2d[int],
    actuator: wp.array2d[float], spring: wp.array2d[float], damper: wp.array2d[float],
    gravity: wp.array2d[float], passive: wp.array2d[float], mass: wp.array2d[float], implicit: wp.array2d[float],
):
    w, j = wp.tid()
    # Each packed entry has a unique owner. The original row walk clears
    # the matrix first, but here each entry is completely overwritten.
    a, b = row[j], col[j]
    projected = math.inert_vec(crb[w, bodies[a]], cdof[w, a])
    value = wp.dot(cdof[w, b], projected)
    if a == b:
        value += armature[w % armature.shape[0], a]
    mass[w, j] = value
    ds = w % damping.shape[0]
    if a == b:
        value += dt[w % dt.shape[0]] * damping[ds, a]
    implicit[w, j] = value
    if j >= 31:
        return
    resist = -qvel[w, j] * damping[ds, j]
    spring[w, j] = 0.0
    gravity[w, j] = 0.0
    damper[w, j] = resist
    passive[w, j] = resist
    if j < 6:
        actuator[w, j] = 0.0
        return
    u = motor[j - 6]
    rowadr[w, u] = u
    rownnz[w, u] = 1
    colind[w, u] = j
    moment[w, u] = 1.0
    length[w, u] = qpos[w, j + 1]
    velocity[w, u] = qvel[w, j]
    command = _limit(ctrl[w, u], control_range[w % control_range.shape[0], u])
    torque = _limit(command, motor_range[w % motor_range.shape[0], u])
    force[w, u] = torque
    actuator[w, j] = _limit(torque, joint_range[w % joint_range.shape[0], j - 5])


@wp.kernel(enable_backward=False)
def _generalized(
    body: wp.array[int], ancestor: wp.array2d[int], root: wp.array[int],
    cdof: wp.array2d[wp.spatial_vector], internal: wp.array2d[wp.spatial_vector],
    external: wp.array2d[wp.spatial_vector], pos: wp.array2d[wp.vec3], com: wp.array2d[wp.vec3],
    passive: wp.array2d[float], actuator: wp.array2d[float], applied: wp.array2d[float],
    bias: wp.array2d[float], smooth: wp.array2d[float],
):
    w, j = wp.tid()
    axis = cdof[w, j]
    b = body[j]
    force = wp.dot(axis, internal[w, b])
    bias[w, j] = force
    value = passive[w, j] - force + actuator[w, j] + applied[w, j]
    # External wrenches are linear first, whereas cdof is angular first.
    angular = wp.spatial_top(axis)
    jac = wp.spatial_vector(wp.spatial_bottom(axis), angular)
    load = float(0.0)
    for i in range(b, 28):
        wrench = external[w, i]
        if wrench == wp.spatial_vector() or ancestor[i, j] == 0:
            continue
        arm = pos[w, i] - com[w, root[i]]
        load += wp.dot(jac, wrench) + wp.dot(wp.cross(angular, arm), wp.spatial_top(wrench))
    smooth[w, j] = value + load


class Drive:
    def __init__(self, m, d, factors):
        self.m, self.d = m, d
        self.matrix = wp.empty_like(d.M)
        self.factors = factors
        self.acc = wp.empty_like(d.qacc)
        self.indices = wp.to_torch(m.actuator_trnid)[:, 0].argsort().to(torch.int32)
        self.motor = wp.from_torch(self.indices)
        _drive.module.load(d.qacc.device)

    def forces(self):
        m, d = self.m, self.d
        wp.launch(_drive, dim=(d.nworld, m.nC), inputs=[
            self.motor, m.actuator_ctrlrange, m.actuator_forcerange, m.jnt_actfrcrange, m.dof_damping,
            m.opt.timestep, m.M_hinit_i, m.M_colind, m.dof_bodyid, m.dof_armature, d.cdof, d.crb, d.ctrl, d.qpos, d.qvel,
        ], outputs=[
            d.actuator_length, d.actuator_velocity, d.actuator_force,
            d.actuator_moment, d.moment_rowadr, d.moment_rownnz, d.moment_colind,
            d.qfrc_actuator, d.qfrc_spring, d.qfrc_damper, d.qfrc_gravcomp, d.qfrc_passive, d.M, self.matrix,
        ])

    def implicit(self):
        m, d = self.m, self.d
        self.factors.implicit(self.matrix, self.acc)
        # Motors have neither activation nor control history. The solve has
        # updated velocity and warm start, leaving integration and overflow checks.
        wp.launch(forward._next_position, dim=(d.nworld, m.njnt), inputs=[
            m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, d.qvel, 1.0], outputs=[d.qpos])
        wp.launch(forward._next_time_builder(bool(m.opt.warn_overflow)), dim=d.nworld, inputs=[
            m.opt.timestep, m.is_sparse, d.nefc, d.time, d.efc.J_rownnz, d.efc.J_rowadr,
            d.nworld, d.naconmax, d.njmax, d.njmax_nnz, d.nacon, d.ncollision,
        ], outputs=[d.time, d.overflow])

    def fwd_acceleration(self):
        # Warm-started Newton reads qacc_warmstart, never qacc_smooth. Implicit
        # integration solves a different matrix. Skip only the unused factor
        # and its private qLD, qLDiagInv and qacc_smooth scratch buffers.
        m, d = self.m, self.d
        wp.launch(_generalized, dim=(d.nworld, m.nv), inputs=[
            m.dof_bodyid, m.body_isdofancestor, m.body_rootid, d.cdof, d.cfrc_int,
            d.xfrc_applied, d.xipos, d.subtree_com, d.qfrc_passive, d.qfrc_actuator, d.qfrc_applied,
        ], outputs=[d.qfrc_bias, d.qfrc_smooth])
