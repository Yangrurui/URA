"""Compute spatial velocity and bias acceleration along each root-to-body path."""

import torch
import warp as wp
from mujoco_warp._src import math, smooth


@wp.kernel(enable_backward=False)
def _forward(
    path: wp.array2d[int], gravity: wp.array[wp.vec3], qvel: wp.array2d[float],
    cdof: wp.array2d[wp.spatial_vector],
    vel: wp.array2d[wp.spatial_vector], deriv: wp.array2d[wp.spatial_vector],
    acc: wp.array2d[wp.spatial_vector],
):
    w, b = wp.tid()
    v = wp.spatial_vector()
    a = wp.spatial_vector(wp.vec3(0.0), -gravity[w % gravity.shape[0]])
    if b >= 2:
        for j in range(3):
            v += cdof[w, j] * qvel[w, j]
        # The three rotational axes use the same pre-rotation velocity.
        translation = v
        for j in range(3, 6):
            rate = math.motion_cross(translation, cdof[w, j])
            if b == 2:
                deriv[w, j - 3] = wp.spatial_vector()
                deriv[w, j] = rate
            v += cdof[w, j] * qvel[w, j]
            a += rate * qvel[w, j]
        for i in range(path.shape[0]):
            j = path[i, b]
            if j < 0:
                break
            rate = math.motion_cross(v, cdof[w, j])
            if j == b + 3:
                deriv[w, j] = rate
            v += cdof[w, j] * qvel[w, j]
            a += rate * qvel[w, j]
    vel[w, b] = v
    acc[w, b] = a


def supported(m):
    parents = m.body_parentid.numpy().tolist()
    return (
        parents[:3] == [0, 0, 0] and all(2 <= parents[b] < b for b in range(3, 28))
        and m.body_dofnum.numpy().tolist() == [0, 0, 6] + [1] * 25
        and m.dof_bodyid.numpy().tolist() == [2] * 6 + list(range(3, 28))
        and m.jnt_bodyid.numpy().tolist() == list(range(2, 28))
    )


def prepare(m, d):
    parents = m.body_parentid.numpy().tolist()
    paths = [[], [], []]
    for b in range(3, 28):
        paths.append([*paths[parents[b]], b + 3])
    depth = max(map(len, paths))
    rows = [p + [-1] * (depth - len(p)) for p in paths]
    device = wp.to_torch(d.qvel).device
    path = wp.from_torch(torch.tensor(rows, dtype=torch.int32, device=device).T.contiguous())
    _forward.module.load(d.qacc.device)

    def compute():
        wp.launch(_forward, dim=(d.nworld, m.nbody), inputs=[path, m.opt.gravity, d.qvel, d.cdof],
                  outputs=[d.cvel, d.cdof_dot, d.cacc])
        # Preserve the rounding boundary before the spatial inertia product.
        smooth._rne_cfrc(m, d)

    return compute
