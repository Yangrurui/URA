"""Pure PyTorch differentiable Forward Kinematics (FK) for canonical 31-slot humanoids.

Computes exact world poses (and analytic linear/angular velocities) of the 14 canonical tracked bodies:
    body_pos_w:  (..., 14, 3)
    body_quat_w: (..., 14, 4)  [wxyz]
    body_rot_w:  (..., 14, 3, 3)
Handles arbitrary MJCF joint offsets (jnt_pos), non-identity body_quat, and intermediate fixed bodies,
matching MuJoCo xpos / xquat to < 1e-5 m with full autograd support through (root_pos, root_quat, q, qd).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn as nn

from .interfaces import (
    NUM_TRACKED_BODIES,
    WAVState,
    axis_angle_to_mat,
    mat_to_quat,
    mm3,
    mv3,
    quat_to_mat,
)
from .morphology import RobotMorphology, build_morphology


class DifferentiableFK(nn.Module):
    """Differentiable tree-order PyTorch FK matching MuJoCo xpos/xquat."""

    def __init__(self, morph: RobotMorphology, device: torch.device | str = "cpu"):
        super().__init__()
        self.robot_name = morph.name
        self.tracked_body_names = morph.tracked_body_names
        m = mujoco.MjModel.from_xml_path(morph.mjcf_path)

        native_to_slot_by_name = {
            name: morph.native_to_slot[k] for k, name in enumerate(morph.native_joint_names)
        }

        # Walk all bodies 1..nbody-1 in MuJoCo topological order (parents always precede children)
        body_names: list[str] = []
        parent_idx: list[int] = []
        slot_idx: list[int] = []  # -1 for root/fixed, 0..30 for hinge joint
        is_root: list[bool] = []
        axes: list[np.ndarray] = []
        off_p: list[np.ndarray] = []
        off_q: list[np.ndarray] = []
        jnt_p: list[np.ndarray] = []
        mj_to_local: dict[int, int] = {}

        for b in range(1, m.nbody):
            if m.body_jntnum[b] > 1:
                raise ValueError(f"Multiple joints on body {m.body(b).name} require separate links")
            name = m.body(b).name
            local_i = len(body_names)
            mj_to_local[b] = local_i
            body_names.append(name)

            pb = int(m.body_parentid[b])
            parent_idx.append(-1 if pb == 0 else mj_to_local[pb])
            off_p.append(m.body_pos[b].copy())
            off_q.append(m.body_quat[b].copy())

            if m.body_jntnum[b] == 0:
                slot_idx.append(-1)
                is_root.append(False)
                axes.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
                jnt_p.append(np.zeros(3, dtype=np.float64))
            else:
                jid = int(m.body_jntadr[b])
                if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                    slot_idx.append(-1)
                    is_root.append(True)
                    axes.append(np.array([0.0, 0.0, 1.0], dtype=np.float64))
                    jnt_p.append(np.zeros(3, dtype=np.float64))
                elif m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
                    jname = m.joint(jid).name
                    slot_idx.append(native_to_slot_by_name[jname])
                    is_root.append(False)
                    ax = m.jnt_axis[jid].copy()
                    ax = ax / max(float(np.linalg.norm(ax)), 1e-8)
                    axes.append(ax)
                    jnt_p.append(m.jnt_pos[jid].copy())
                else:
                    raise ValueError(f"Expected a free root or hinge at {name}")

        self.body_names = tuple(body_names)
        self.parent_idx = tuple(parent_idx)
        self.slot_idx = tuple(slot_idx)
        self.is_root = tuple(is_root)
        self.num_bodies = len(body_names)

        # Indices of the 14 tracked bodies and minimal ancestor chain needed to compute them
        self.tracked_idx = tuple(body_names.index(n) for n in morph.tracked_body_names)
        assert len(self.tracked_idx) == NUM_TRACKED_BODIES
        need: set[int] = set()
        for t in self.tracked_idx:
            cur = t
            while cur >= 0 and cur not in need:
                need.add(cur)
                cur = parent_idx[cur]
        self._active_order = tuple(sorted(need))

        self.register_buffer("axes", torch.tensor(np.array(axes), dtype=torch.float32, device=device))
        self.register_buffer("off_p", torch.tensor(np.array(off_p), dtype=torch.float32, device=device))
        off_R = quat_to_mat(torch.tensor(np.array(off_q), dtype=torch.float32, device=device))
        self.register_buffer("off_R", off_R)
        self.register_buffer("jnt_p", torch.tensor(np.array(jnt_p), dtype=torch.float32, device=device))
        roots = [i for i in self._active_order if is_root[i]]
        if len(roots) != 1 or roots[0] != self._active_order[0]:
            raise ValueError("Tracked bodies must share a single free root")
        links = self._active_order[1:]
        self._root_branches = sum(parent_idx[i] == roots[0] for i in links)
        self._has_jnt_p = tuple(bool(np.any(x)) for x in jnt_p)
        hinges = [i for i in links if slot_idx[i] >= 0]
        offsets = [m.qpos0[m.jnt_qposadr[m.body_jntadr[i + 1]]] for i in hinges]
        self.register_buffer("_qref", self.axes.new_tensor(offsets), persistent=False)
        self.register_buffer("_hinges", torch.tensor(hinges, dtype=torch.long, device=device), persistent=False)
        slots = [slot_idx[i] for i in hinges]
        self._slot_order = tuple(slots)
        self.register_buffer("_slots", torch.tensor(slots, dtype=torch.long, device=device), persistent=False)

    def _hinge_angles(self, q):
        # CUDA index_select backward can round subnormal gradients to zero.
        # Slots are injective, so no accumulation is needed for the adjoint.
        if not q.requires_grad or not self._slot_order:
            return q.index_select(-1, self._slots) - self._qref
        slots = q.unbind(-1)
        return torch.stack([slots[i] for i in self._slot_order], -1) - self._qref

    def _tree(self, pos, quat, q, vel=None, ang=None, qd=None):
        """Batch independent hinge rotations, then propagate links in MJCF order.

        The order of gradient accumulation at a branch matters for long mixed-
        precision rollouts. Keep each parent in the graph as a separate tensor.
        """
        return self._propagate(pos, quat_to_mat(quat), vel, ang, q, qd)

    def trajectory_row(self, state):
        """Keep the root's adjoint edges at this timestep, even when link FK is deferred.

        Root position is consumed by each child and the tracked root separately.
        Combining those contributions before the recurrent gradient changes FP32
        addition order. The views preserve independent edges without copying data.
        """
        v, w = state.world_lin_vel(), state.world_ang_vel()
        rotation = state.rot_mat()
        p = state.root_pos
        branches = tuple(p.view_as(p) for _ in range(self._root_branches))
        fields = (p, rotation, v, w, state.q, state.qd)
        return tuple(x.view_as(x) for x in fields) + branches

    def trajectory_bodies(self, fields):
        # For 32-way Adam rollouts larger products change the cuBLAS rounding.
        chunks = zip(*(x.split(512) for x in fields), strict=True)
        results = (self._propagate(*chunk) for chunk in chunks)
        return tuple(map(torch.cat, zip(*results, strict=True)))

    def _propagate(self, pos, rotation, vel, ang, q, qd, *branches):
        root = self._active_order[0]
        nodes = {root: (pos, rotation, vel, ang)}
        parents = iter(branches)
        axes = self.axes.index_select(0, self._hinges)
        angles = self._hinge_angles(q)
        rotations = iter(axis_angle_to_mat(axes, angles).unbind(-3))
        for i in self._active_order[1:]:
            p, rotation, v, w = nodes[self.parent_idx[i]]
            if branches and self.parent_idx[i] == root:
                p = next(parents)
            basis = mm3(rotation, self.off_R[i])
            slot = self.slot_idx[i]
            world = mm3(basis, next(rotations)) if slot >= 0 else basis
            spin = w
            if qd is not None and slot >= 0:
                spin = w + mv3(basis, self.axes[i]) * qd[..., slot:slot + 1]
            arm = self.off_p[i]
            if self._has_jnt_p[i]:
                arm = arm + mv3(self.off_R[i], self.jnt_p[i])
            arm = mv3(rotation, arm)
            point = p + arm
            speed = v + torch.linalg.cross(w, arm) if qd is not None else None
            if self._has_jnt_p[i]:
                radius = -mv3(world, self.jnt_p[i])
                point = point + radius
                if qd is not None:
                    speed = speed + torch.linalg.cross(spin, radius)
            nodes[i] = point, world, speed, spin

        def tracked(column, dim=-2):
            return torch.stack([nodes[i][column] for i in self.tracked_idx], dim=dim)

        points, world_R = tracked(0), tracked(1, -3)
        poses = points, mat_to_quat(world_R), world_R
        if qd is None:
            return poses
        return (*poses, tracked(2), tracked(3))

    def forward(self, root_pos: torch.Tensor, root_quat: torch.Tensor, q_slot: torch.Tensor):
        """World positions, wxyz quaternions and rotation matrices for all 14 bodies."""
        return self._tree(root_pos, root_quat, q_slot)

    def forward_with_vel(self, root_pos, root_quat, root_lin_vel_w, root_ang_vel_w, q_slot, qd_slot):
        """World poses plus analytic world-frame linear and angular velocities."""
        return self._tree(root_pos, root_quat, q_slot, root_lin_vel_w, root_ang_vel_w, qd_slot)

    @torch.no_grad()
    def reference_trajectory(self, *fields, chunk_size=32768):
        """Limit peak memory when precomputing long clips."""
        chunks = zip(*(x.split(chunk_size) for x in fields), strict=True)
        batches = (self.forward_with_vel(*chunk) for chunk in chunks)
        return tuple(map(torch.cat, zip(*batches, strict=True)))

    def forward_state(self, state: WAVState) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(state.root_pos, state.root_quat, state.q)

    def forward_state_with_vel(
        self, state: WAVState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_with_vel(
            state.root_pos,
            state.root_quat,
            state.world_lin_vel(),
            state.world_ang_vel(),
            state.q,
            state.qd,
        )


def build_fk(robot_name: str, device: torch.device | str = "cpu") -> DifferentiableFK:
    morph = build_morphology(robot_name, device=device)
    return DifferentiableFK(morph, device=device)
