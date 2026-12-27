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
    NUM_SLOTS,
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
                else:
                    jname = m.joint(jid).name
                    slot_idx.append(native_to_slot_by_name[jname])
                    is_root.append(False)
                    ax = m.jnt_axis[jid].copy()
                    ax = ax / max(float(np.linalg.norm(ax)), 1e-8)
                    axes.append(ax)
                    jnt_p.append(m.jnt_pos[jid].copy())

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
        self._has_jnt_p = tuple(bool(np.linalg.norm(jp) > 1e-8) for jp in jnt_p)

    def forward(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        q_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute world positions, quaternions (wxyz), and rotation matrices of 14 tracked bodies.

        Args:
            root_pos: (..., 3)
            root_quat: (..., 4) wxyz
            q_slot: (..., 31) canonical joint angles (rad)
        Returns:
            body_pos_w:  (..., 14, 3)
            body_quat_w: (..., 14, 4) wxyz
            body_rot_w:  (..., 14, 3, 3)
        """
        R_root = quat_to_mat(root_quat)
        pos_list: list[torch.Tensor | None] = [None] * self.num_bodies
        rot_list: list[torch.Tensor | None] = [None] * self.num_bodies

        for i in self._active_order:
            if self.is_root[i]:
                pos_list[i] = root_pos
                rot_list[i] = R_root
                continue
            p_par = pos_list[self.parent_idx[i]]
            R_par = rot_list[self.parent_idx[i]]
            assert p_par is not None and R_par is not None
            R_base = mm3(R_par, self.off_R[i])
            s = self.slot_idx[i]
            if s >= 0:
                R_jnt = axis_angle_to_mat(self.axes[i], q_slot[..., s])
                R_i = mm3(R_base, R_jnt)
                if self._has_jnt_p[i]:
                    # Pivot around jnt_pos in body frame
                    dp_local = self.off_p[i] + mv3(self.off_R[i], self.jnt_p[i] - mv3(R_jnt, self.jnt_p[i]))
                    p_i = p_par + mv3(R_par, dp_local)
                else:
                    p_i = p_par + mv3(R_par, self.off_p[i])
            else:
                R_i = R_base
                p_i = p_par + mv3(R_par, self.off_p[i])
            pos_list[i] = p_i
            rot_list[i] = R_i

        body_pos = torch.stack([pos_list[i] for i in self.tracked_idx], dim=-2)
        body_rot = torch.stack([rot_list[i] for i in self.tracked_idx], dim=-3)
        body_quat = mat_to_quat(body_rot)
        return body_pos, body_quat, body_rot

    def forward_with_vel(
        self,
        root_pos: torch.Tensor,
        root_quat: torch.Tensor,
        root_lin_vel_w: torch.Tensor,
        root_ang_vel_w: torch.Tensor,
        q_slot: torch.Tensor,
        qd_slot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute world poses AND analytic linear/angular velocities of the 14 tracked bodies.

        Returns:
            body_pos_w:     (..., 14, 3)
            body_quat_w:    (..., 14, 4) wxyz
            body_rot_w:     (..., 14, 3, 3)
            body_lin_vel_w: (..., 14, 3)
            body_ang_vel_w: (..., 14, 3)
        """
        R_root = quat_to_mat(root_quat)
        pos_list: list[torch.Tensor | None] = [None] * self.num_bodies
        rot_list: list[torch.Tensor | None] = [None] * self.num_bodies
        vel_list: list[torch.Tensor | None] = [None] * self.num_bodies
        ang_list: list[torch.Tensor | None] = [None] * self.num_bodies

        for i in self._active_order:
            if self.is_root[i]:
                pos_list[i] = root_pos
                rot_list[i] = R_root
                vel_list[i] = root_lin_vel_w
                ang_list[i] = root_ang_vel_w
                continue
            pi = self.parent_idx[i]
            p_par, R_par = pos_list[pi], rot_list[pi]
            v_par, w_par = vel_list[pi], ang_list[pi]
            assert p_par is not None and R_par is not None and v_par is not None and w_par is not None

            R_base = mm3(R_par, self.off_R[i])
            s = self.slot_idx[i]
            if s >= 0:
                R_jnt = axis_angle_to_mat(self.axes[i], q_slot[..., s])
                R_i = mm3(R_base, R_jnt)
                axis_w = mv3(R_base, self.axes[i])
                w_rel = axis_w * qd_slot[..., s : s + 1]
                w_i = w_par + w_rel
                if self._has_jnt_p[i]:
                    pivot_w = p_par + mv3(R_par, self.off_p[i] + mv3(self.off_R[i], self.jnt_p[i]))
                    r_par_to_piv = pivot_w - p_par
                    v_piv = v_par + torch.cross(w_par, r_par_to_piv, dim=-1)
                    r_piv_to_body = -mv3(R_i, self.jnt_p[i])
                    p_i = pivot_w + r_piv_to_body
                    v_i = v_piv + torch.cross(w_i, r_piv_to_body, dim=-1)
                else:
                    r_w = mv3(R_par, self.off_p[i])
                    p_i = p_par + r_w
                    v_i = v_par + torch.cross(w_par, r_w, dim=-1)
            else:
                R_i = R_base
                r_w = mv3(R_par, self.off_p[i])
                p_i = p_par + r_w
                v_i = v_par + torch.cross(w_par, r_w, dim=-1)
                w_i = w_par

            pos_list[i] = p_i
            rot_list[i] = R_i
            vel_list[i] = v_i
            ang_list[i] = w_i

        body_pos = torch.stack([pos_list[i] for i in self.tracked_idx], dim=-2)
        body_rot = torch.stack([rot_list[i] for i in self.tracked_idx], dim=-3)
        body_quat = mat_to_quat(body_rot)
        body_vel = torch.stack([vel_list[i] for i in self.tracked_idx], dim=-2)
        body_ang = torch.stack([ang_list[i] for i in self.tracked_idx], dim=-2)
        return body_pos, body_quat, body_rot, body_vel, body_ang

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
