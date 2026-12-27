"""Small batch rigid-body reductions for the 28-body Adam graph."""

from functools import lru_cache
from itertools import zip_longest

import torch


_REDUCE = r"""
// A warp holds one spatial component of every body in the world.
// Read every child on the same instruction, then add siblings in tree order.
__global__ void reduce_tree(const int *schedule, int steps, const float *in, float *out,
                            const float *mass, int nm, const float *submass, int ns) {
    int b=threadIdx.x, w=blockIdx.x, width=gridDim.y;
    int idx=(28*w+b)*width+blockIdx.y;
    float x=b<28 ? in[idx] : 0.f;
    if (width==3 && b<28) x=__fmul_rn(x, mass[28*(w%nm)+b]);
    for (int i=0;i<steps;i++) {
        int child=schedule[i*32+b];
        float y=__shfl_sync(0xffffffff,x,child & 31);
        // Composite inertia does not accumulate children into the fixed world.
        if (child>=0 && (width!=10 || b!=0)) x=__fadd_rn(x,y);
    }
    if (b>=28) return;
    if (width==3) {
        float m=submass[28*(w%ns)+b];
        if (m!=0.f) x/=m;
    }
    out[idx]=x;
}
"""


@lru_cache(maxsize=4)
def _compile(device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(_REDUCE, "reduce_tree")


def schedule(parents, levels):
    """Serialize siblings, leaving disjoint subtrees parallel within a depth."""
    rows = []
    for level in reversed(levels):
        children = [[] for _ in range(32)]
        for node in level:
            if node:
                children[parents[node]].append(node)
        rows.extend(zip_longest(*children, fillvalue=-1))
    return rows


class BodyTree:
    def __init__(self, m, d):
        import warp as wp

        self.m, self.d = m, d
        device = wp.to_torch(d.qpos).device
        self.kernel = _compile(device)
        rows = schedule(m.body_parentid.numpy().tolist(), [x.numpy().tolist() for x in m.body_tree])
        self.schedule = torch.tensor(rows, dtype=torch.int32, device=device)

    def reduce(self, source, target):
        import warp as wp

        m, d = self.m, self.d
        x, y = wp.to_torch(source), wp.to_torch(target)
        mass, submass = wp.to_torch(m.body_mass), wp.to_torch(m.body_subtreemass)
        self.kernel(grid=(d.nworld, x.shape[-1], 1), block=(32, 1, 1), args=[
            self.schedule, self.schedule.shape[0], x, y, mass, mass.shape[0], submass, submass.shape[0]])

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
