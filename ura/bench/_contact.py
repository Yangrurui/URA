"""Handle dense pyramidal contact rows independently on the small Adam graph."""

from copy import copy

import warp as wp
from mujoco_warp._src import constraint, support, types


@wp.kernel(enable_backward=False)
def contact_rows(
    root: wp.array[int], body: wp.array[int], ancestor: wp.array2d[int],
    ne: wp.array[int], nf: wp.array[int], nl: wp.array[int], nefc: wp.array[int],
    vel: wp.array2d[float], com: wp.array2d[wp.vec3], cdof: wp.array2d[wp.spatial_vector],
    address: wp.array2d[int], ids: wp.array2d[int], dim: wp.array[int],
    geom: wp.array[wp.vec2i], pos: wp.array[wp.vec3], frame: wp.array[wp.mat33],
    friction: wp.array[types.vec5], jac: wp.array3d[float], jv: wp.array2d[float],
):
    w, row, j = wp.tid()
    if row < ne[w] + nf[w] + nl[w] or row >= nefc[w]:
        return
    c = ids[w, row]
    value = float(0.0)
    speed = float(0.0)
    if j < 31:
        a = body[geom[c][0]]
        b = body[geom[c][1]]
        dof = cdof[w, j]
        pa = support._compute_jacp(dof, pos[c] - com[w, root[a]], ancestor[a, j])
        pb = support._compute_jacp(dof, pos[c] - com[w, root[b]], ancestor[b, j])
        value = wp.dot(pb - pa, frame[c][0])
        if dim[c] > 1:
            # Two opposite edges per friction axis. Spin and rolling use angular rows.
            edge = row - address[c, 0]
            axis = edge // 2
            angular = support._compute_jacr(dof, ancestor[b, j]) - support._compute_jacr(dof, ancestor[a, j])
            tangent = wp.where(axis < 2, pb - pa, angular)
            sign = 1.0 - 2.0 * float(edge & 1)
            value += wp.dot(tangent, frame[c][(axis + 1) % 3]) * (sign * friction[c][axis])
        speed = vel[w, j]
    jac[w, row, j] = value
    total = wp.tile_reduce(wp.add, wp.tile(value * speed))
    if j == 0:
        jv[w, row] = total[0]


class Contacts:
    def __init__(self, m, d):
        self.m, self.d = m, d
        # Let Warp assemble all noncontact rows with the original flags and arrays.
        # Only this local options copy defers contacts to the launches below.
        self.joints = copy(m)
        self.joints.opt = copy(m.opt)
        self.joints.opt.disableflags = int(m.opt.disableflags) | int(types.DisableBit.CONTACT)
        self.nnz = wp.empty((d.nworld,), dtype=int, device=d.qacc.device)
        contact_rows.module.load(d.qacc.device, block_dim=32)

    def jacobian(self):
        m, d = self.m, self.d
        c, e = d.contact, d.efc
        e.Jqvel.zero_()
        wp.launch_tiled(contact_rows, dim=(d.nworld, d.njmax), inputs=[
            m.body_rootid, m.geom_bodyid, m.body_isdofancestor, d.ne, d.nf, d.nl, d.nefc, d.qvel,
            d.subtree_com, d.cdof, c.efc_address, e.id, c.dim, c.geom, c.pos, c.frame, c.friction,
        ], outputs=[e.J, e.Jqvel], block_dim=32)

    def assemble(self):
        m, d = self.m, self.d
        c, e = d.contact, d.efc
        constraint.make_constraint(self.joints, d)
        wp.launch(constraint._efc_contact_init(m.opt.cone, False, True), dim=d.naconmax, inputs=[
            m.body_weldid, m.body_dofnum, m.body_dofadr, m.dof_parentid, m.geom_bodyid, d.njmax,
            d.njmax_nnz, d.nacon, c.dist, c.dim, c.includemargin, c.worldid, c.geom, c.type,
        ], outputs=[d.nefc, c.efc_address, e.id, e.jtdaj_adr, e.jtdaj_nrow, e.jtdaj_nblock,
                    e.J_rownnz, e.J_rowadr, self.nnz])
        self.jacobian()
        wp.launch(constraint._efc_contact_update(m.opt.cone), dim=(d.naconmax, int(m.nmaxpyramid)), inputs=[
            m.opt.timestep, m.opt.disableflags, m.opt.impratio_invsqrt, m.body_invweight0, m.geom_bodyid,
            c.efc_address, e.Jqvel, d.nacon, c.dist, c.dim, c.includemargin, c.worldid, c.geom, c.friction,
            c.solref, c.solreffriction, c.solimp, c.type,
        ], outputs=[e.type, e.id, e.pos, e.margin, e.D, e.vel, e.aref, e.frictionloss])
