"""Small batch rigid-body reductions for the 28-body Adam graph."""

from functools import lru_cache
from itertools import zip_longest

import torch


_REDUCE = r"""
// A warp holds one spatial component of every body in the world.
// Read every child on the same instruction, then add siblings in tree order.
__device__ __forceinline__ float combine(float x, unsigned parent, int source) {
    float y=__shfl_sync(0xffffffff,x,source);
    return parent ? __fadd_rn(x,y) : x;
}

extern "C" __global__ void reduce_tree(const float *in, float *out,
                            const float *mass, int nm, const float *submass, int ns) {
    int b=threadIdx.x, w=blockIdx.x, width=gridDim.y;
    int idx=(28*w+b)*width+blockIdx.y;
    float x=b<28 ? in[idx] : 0.f;
    if (width==3 && b<28) x=__fmul_rn(x, mass[28*(w%nm)+b]);
    // Composite inertia excludes the fixed world.
    unsigned bit=(width==10 && b==0) ? 0u : (1u<<b);
    // CHILD_ADDITIONS
    if (b>=28) return;
    if (width==3) {
        float m=submass[28*(w%ns)+b];
        if (m!=0.f) x/=m;
    }
    out[idx]=x;
}
"""


@lru_cache(maxsize=4)
def _compile(device, moves):
    lines = [f"x=combine(x, bit & {mask}u, b+({offset}));" for mask, offset in moves]
    with torch.cuda.device(device):
        code = _REDUCE.replace("// CHILD_ADDITIONS", "\n".join(lines))
        return torch.cuda._compile_kernel(code, "reduce_tree")


def schedule(parents, levels):
    """Serialize siblings, leaving disjoint subtrees parallel within a depth."""
    rows = []
    for level in reversed(levels):
        children = [[] for _ in range(32)]
        for node in level:
            if node:
                children[parents[node]].append(node)
        rows.extend(zip_longest(*children, fillvalue=-1))
    moves = []
    for row in rows:
        # Nodes with the same child offset can use a single warp shuffle.
        masks = {}
        for body, child in enumerate(row):
            if child >= 0:
                delta = child - body
                masks[delta] = masks.get(delta, 0) | (1 << body)
        moves.extend((mask, delta) for delta, mask in masks.items())
    return tuple(moves)


class BodyTree:
    def __init__(self, m, d):
        import warp as wp

        self.m, self.d = m, d
        device = wp.to_torch(d.qpos).device
        moves = schedule(m.body_parentid.numpy().tolist(), [x.numpy().tolist() for x in m.body_tree])
        self.kernel = _compile(device, moves)

    def reduce(self, source, target):
        import warp as wp

        m, d = self.m, self.d
        x, y = wp.to_torch(source), wp.to_torch(target)
        mass, submass = wp.to_torch(m.body_mass), wp.to_torch(m.body_subtreemass)
        self.kernel(grid=(d.nworld, x.shape[-1], 1), block=(32, 1, 1), args=[
            x, y, mass, mass.shape[0], submass, submass.shape[0]])

    def com_pos(self):
        import warp as wp
        from mujoco_warp._src import smooth

        m, d = self.m, self.d
        self.reduce(d.xipos, d.subtree_com)
        wp.launch(smooth._cinert, dim=(d.nworld, m.nbody), inputs=[
            m.body_rootid, m.body_mass, m.body_inertia, d.xipos, d.ximat, d.subtree_com], outputs=[d.cinert])
        wp.launch(smooth._cdof, dim=(d.nworld, m.njnt), inputs=[
            m.body_rootid, m.jnt_type, m.jnt_dofadr, m.jnt_bodyid, d.xmat, d.xanchor, d.xaxis, d.subtree_com],
            outputs=[d.cdof])

    def crb(self):
        import warp as wp
        from mujoco_warp._src import smooth

        m, d = self.m, self.d
        self.reduce(d.cinert, d.crb)
        d.M.zero_()
        wp.launch(smooth._M, dim=(d.nworld, m.nv), inputs=[
            m.dof_bodyid, m.dof_parentid, m.dof_armature, m.M_rownnz, m.M_rowadr, d.cdof, d.crb], outputs=[d.M])

    def rne(self):
        import warp as wp
        from mujoco_warp._src import smooth

        m, d = self.m, self.d
        smooth._rne_cacc_world(m, d)
        smooth._rne_cacc_forward(m, d, flg_acc=False)
        smooth._rne_cfrc(m, d)
        self.reduce(d.cfrc_int, d.cfrc_int)
        wp.launch(smooth._qfrc_bias, dim=(d.nworld, m.nv), inputs=[m.dof_bodyid, d.cdof, d.cfrc_int],
                  outputs=[d.qfrc_bias])
