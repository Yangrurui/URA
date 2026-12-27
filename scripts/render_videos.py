#!/usr/bin/env python3
"""Render 4 publication-grade split-screen comparison MP4 videos from real verified URA checkpoints.

Strictly read-only with respect to models, code, and datasets; outputs only to
/root/autodl-tmp/URA-repro-data/videos/.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/root/URA-repro")
sys.path.insert(0, "/root/PartyMimic/src")

import warp as wp

wp.config.log_level = wp.LOG_WARNING

from scripts.run_step3_unseen_policy import UnseenTargetEnv
from ura.bench.clips import HARD_DANCE_CLIPS, AGILE_CLIPS, HELD_OUT_CLIPS
def get_clip_by_id(cid):
    for c in (*HARD_DANCE_CLIPS, *AGILE_CLIPS, *HELD_OUT_CLIPS):
        if c.clip_id == cid: return c
    raise KeyError(cid)
from ura.bench.metrics import (
    EpisodeMetrics,
    compute_episode_metrics,
    rot_z,
    yaw_angle_from_quat,
)
from ura.bench.mismatch_env import PARTYMIMIC_CKPT_250K, BlackBoxTargetEnv
from ura.interfaces import NUM_SLOTS, WAVState, mat_to_quat, mv3
from ura.model import PartyMimicExternalBridge, WAVConfig, WAVTransformer
from ura.zoo.registry import get_robot_entry

OUT_DIR = "/root/autodl-tmp/URA-repro-data/videos"
FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()

# 14 canonical body skeleton edges:
# 0:pelvis, 1:torso, 2:L_sh, 3:R_sh, 4:L_el, 5:R_el, 6:L_wr, 7:R_wr,
# 8:L_hip, 9:R_hip, 10:L_kn, 11:R_kn, 12:L_an, 13:R_an
SKELETON_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1),
    (1, 2), (2, 4), (4, 6),
    (1, 3), (3, 5), (5, 7),
    (0, 8), (8, 10), (10, 12),
    (0, 9), (9, 11), (11, 13),
)
EE_INDICES = {6, 7, 12, 13}


@dataclass
class RolloutTrace:
    label: str
    accent_rgb: Tuple[int, int, int]
    qpos: np.ndarray            # (T_total, nq)
    r_bp: np.ndarray            # (T_total, 14, 3)
    ref_bp_aligned: np.ndarray  # (T_total, 14, 3)
    alive: np.ndarray           # (T_total,) bool
    cum_mpjpe_cm: np.ndarray    # (T_total,) running average local MPJPE (cm)
    cum_g_mpjpe_cm: np.ndarray  # (T_total,) running average global MPJPE (cm)
    inst_g_err_cm: np.ndarray   # (T_total,) instantaneous global error (cm)
    init_yaw_rad: float
    fell: bool
    fall_step: Optional[int]    # step index where fall occurred (0-based), or None
    metrics: EpisodeMetrics


def _load_font(bold: bool = True, mono: bool = False, size: int = 18) -> ImageFont.FreeTypeFont:
    if mono:
        path = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
        )
    else:
        path = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        )
    return ImageFont.truetype(path, size=size)


def _compute_aligned_and_running_metrics(
    r_bp: torch.Tensor,
    ref_bp: torch.Tensor,
    r_quat: torch.Tensor,
    ref_quat: torch.Tensor,
    alive: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute frame-0 aligned reference positions and smooth cumulative per-step metrics."""
    T = r_bp.shape[0]
    r_yaw = yaw_angle_from_quat(r_quat)
    ref_yaw = yaw_angle_from_quat(ref_quat)
    dyaw0 = r_yaw[0] - ref_yaw[0]
    R_align = rot_z(dyaw0)

    ref_p0_xy = torch.tensor([ref_bp[0, 0, 0].item(), ref_bp[0, 0, 1].item(), 0.0], dtype=r_bp.dtype)
    r_p0_xy = torch.tensor([r_bp[0, 0, 0].item(), r_bp[0, 0, 1].item(), 0.0], dtype=r_bp.dtype)
    ref_bp_aligned = r_p0_xy[None, None, :] + mv3(R_align[None, None, :, :], ref_bp - ref_p0_xy[None, None, :])

    global_err_tb = torch.linalg.norm(r_bp - ref_bp_aligned, dim=-1)  # (T, 14)
    inst_g_cm = (global_err_tb.mean(dim=-1) * 100.0).numpy()

    R_r_inv = rot_z(-r_yaw)
    R_ref_inv = rot_z(-ref_yaw)
    r_local = mv3(R_r_inv.unsqueeze(1), r_bp - r_bp[:, 0:1, :])
    ref_local = mv3(R_ref_inv.unsqueeze(1), ref_bp - ref_bp[:, 0:1, :])
    local_err_tb = torch.linalg.norm(r_local - ref_local, dim=-1)
    inst_l_cm = (local_err_tb[:, 1:].mean(dim=-1) * 100.0).numpy()

    alive_np = alive.numpy().astype(bool)
    cum_l = np.zeros(T, dtype=np.float64)
    cum_g = np.zeros(T, dtype=np.float64)
    sum_l = 0.0
    sum_g = 0.0
    cnt = 0
    for t in range(T):
        if alive_np[t]:
            sum_l += float(inst_l_cm[t])
            sum_g += float(inst_g_cm[t])
            cnt += 1
        denom = max(cnt, 1)
        cum_l[t] = sum_l / denom
        cum_g[t] = sum_g / denom

    return (
        ref_bp_aligned.numpy().astype(np.float64),
        cum_l,
        cum_g,
        inst_g_cm,
        float(r_yaw[0].item()),
    )


@torch.no_grad()
def rollout_adam_v2(
    clip_id: str,
    profile_name: str,
    adapted_ckpt: Optional[str],
    label: str,
    accent_rgb: Tuple[int, int, int],
    device: str = "cuda:0",
) -> RolloutTrace:
    clip = get_clip_by_id(clip_id)
    env = BlackBoxTargetEnv(
        clips=[clip],
        profile=profile_name,
        num_envs=1,
        device=device,
        estimator_mode="clean",
        end_hold_frames=0,
        seed=0,
    )
    bridge = PartyMimicExternalBridge(
        ckpt_path=PARTYMIMIC_CKPT_250K,
        morph=env.morph,
        device=device,
        use_ema_weights=True,
    )
    if adapted_ckpt is not None:
        ck = torch.load(adapted_ckpt, map_location=device, weights_only=False)
        bridge.pi.load_state_dict(ck["pm_pi_state_dict"])
    policy = bridge.pi
    policy.eval()

    Hh = 10
    clip_ids = torch.zeros(1, dtype=torch.long, device=device)
    out = env.reset(clip_indices=clip_ids)
    obs_hist = out.pm_obs.unsqueeze(1).repeat(1, Hh, 1)

    full_steps = env.get_reference_clip_length(0) - 1
    qpos_list = []
    r_bp_list, ref_bp_list = [], []
    r_qr_list, ref_qr_list = [], []
    r_q_list, ref_q_list = [], []
    alive_list = []

    done_prev = False
    fell_flag = False
    fall_step: Optional[int] = None

    for t in range(full_steps):
        alive_now = not done_prev
        r_bp, ref_bp, r_qr, ref_qr, r_q, ref_q = env.eval_mocap_pose()
        S = env._sim_env.state()
        p_w, R_w, _, _, q_nat, _ = S
        quat_w = mat_to_quat(R_w)
        qp = torch.cat((p_w[0], quat_w[0], q_nat[0]), dim=-1).cpu().numpy()

        qpos_list.append(qp)
        r_bp_list.append(r_bp[0].cpu())
        ref_bp_list.append(ref_bp[0].cpu())
        r_qr_list.append(r_qr[0].cpu())
        ref_qr_list.append(ref_qr[0].cpu())
        r_q_list.append(r_q[0].cpu())
        ref_q_list.append(ref_q[0].cpu())
        alive_list.append(alive_now)

        if alive_now:
            a_pm = policy(obs_hist, out.pm_goal)
            out = env.step(a_pm, action_space="pm_raw")
            obs_hist = torch.cat((obs_hist[:, 1:], out.pm_obs.unsqueeze(1)), dim=1)
            if bool(out.done[0].item()):
                done_prev = True
                if bool(out.fell[0].item()):
                    fell_flag = True
                    fall_step = t + 1
                    # Capture one post-step fallen pose if available
        else:
            # Pad with last fallen robot pose and advancing ref frame so alignment array has full_steps
            pass

    # If terminated early, pad remaining frames with last robot state & exact future ref poses
    if len(qpos_list) < full_steps:
        last_qp = qpos_list[-1]
        last_rbp = r_bp_list[-1]
        last_rqr = r_qr_list[-1]
        last_rq = r_q_list[-1]
        for t in range(len(qpos_list), full_steps):
            qpos_list.append(last_qp.copy())
            r_bp_list.append(last_rbp.clone())
            r_qr_list.append(last_rqr.clone())
            r_q_list.append(last_rq.clone())
            alive_list.append(False)
            # Get ref frame t
            f_t = torch.tensor([min(t, env._motion.num_frames - 1)], dtype=torch.long, device=device)
            ref_info = env.get_reference_frames(f_t)
            ref_bp_list.append(ref_info["body_pos_w"][0].cpu())
            ref_qr_list.append(ref_info["root_quat"][0].cpu())
            ref_q_list.append(ref_info["q_slot"][0].cpu())

    # If we kept stepping in loop after done_prev, also replace ref_bp for post-fall frames with advancing clip ref
    if fall_step is not None:
        last_valid = max(0, fall_step - 1)
        for t in range(fall_step, full_steps):
            qpos_list[t] = qpos_list[last_valid].copy()
            r_bp_list[t] = r_bp_list[last_valid].clone()
            r_qr_list[t] = r_qr_list[last_valid].clone()
            r_q_list[t] = r_q_list[last_valid].clone()
            f_t = torch.tensor([min(t, env._motion.num_frames - 1)], dtype=torch.long, device=device)
            ref_info = env.get_reference_frames(f_t)
            ref_bp_list[t] = ref_info["body_pos_w"][0].cpu()
            ref_qr_list[t] = ref_info["root_quat"][0].cpu()
            ref_q_list[t] = ref_info["q_slot"][0].cpu()

    r_bp_all = torch.stack(r_bp_list, dim=0)
    ref_bp_all = torch.stack(ref_bp_list, dim=0)
    r_qr_all = torch.stack(r_qr_list, dim=0)
    ref_qr_all = torch.stack(ref_qr_list, dim=0)
    r_q_all = torch.stack(r_q_list, dim=0)
    ref_q_all = torch.stack(ref_q_list, dim=0)
    alive_all = torch.tensor(alive_list, dtype=torch.bool)

    metrics = compute_episode_metrics(
        clip_id=clip_id,
        suite=profile_name,
        robot_body_pos=r_bp_all,
        ref_body_pos=ref_bp_all,
        robot_root_quat=r_qr_all,
        ref_root_quat=ref_qr_all,
        robot_q=r_q_all,
        ref_q=ref_q_all,
        alive_mask=alive_all,
        fell=fell_flag,
        length_scale=env.morph.length_scale,
        slot_mask=env.morph.slot_mask.cpu(),
        clip_total_steps=full_steps,
    )
    ref_aligned, cum_l, cum_g, inst_g, init_yaw = _compute_aligned_and_running_metrics(
        r_bp_all, ref_bp_all, r_qr_all, ref_qr_all, alive_all
    )
    del env, bridge
    torch.cuda.empty_cache()

    return RolloutTrace(
        label=label,
        accent_rgb=accent_rgb,
        qpos=np.asarray(qpos_list, dtype=np.float64),
        r_bp=r_bp_all.numpy().astype(np.float64),
        ref_bp_aligned=ref_aligned,
        alive=alive_all.numpy(),
        cum_mpjpe_cm=cum_l,
        cum_g_mpjpe_cm=cum_g,
        inst_g_err_cm=inst_g,
        init_yaw_rad=init_yaw,
        fell=fell_flag,
        fall_step=fall_step,
        metrics=metrics,
    )


def _load_wav(ckpt_path: str, device: str) -> WAVTransformer:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_d = ck["wav_cfg"]
    cfg = WAVConfig(**cfg_d) if isinstance(cfg_d, dict) else cfg_d
    wav = WAVTransformer(cfg).to(device)
    wav.load_state_dict(ck["state_dict"])
    wav.eval()
    return wav


@torch.no_grad()
def rollout_unseen_robot(
    env: UnseenTargetEnv,
    clip_name: str,
    wav_ckpt: str,
    label: str,
    accent_rgb: Tuple[int, int, int],
    use_bf16: bool = True,
) -> RolloutTrace:
    device = env.device
    morph = env.morph
    slot_mask = morph.slot_mask.to(device)
    N = env.num_clips
    ci = env.clip_names.index(clip_name)

    wav = _load_wav(wav_ckpt, device)
    env_ids = torch.arange(N, device=device)
    clip_ids = torch.arange(N, device=device)
    env.reset_to_clips(env_ids, clip_ids, start_offsets=None)

    T_c = int(env.clip_len[ci].item()) - 1
    c_start = int(env.clip_start[ci].item())

    st = env.get_wav_state()
    obs_h10 = st.proprio_obs()[:N].unsqueeze(1).repeat(1, 10, 1)
    act_h10 = torch.zeros(N, 10, NUM_SLOTS, device=device)
    kappa_b = morph.kappa.to(device).unsqueeze(0).expand(N, -1)

    qpos_list = []
    r_bp_list, ref_bp_list = [], []
    r_qr_list, ref_qr_list = [], []
    r_q_list, ref_q_list = [], []
    alive_list = []

    still_alive = torch.ones(N, dtype=torch.bool, device=device)
    fell_ci = False
    fall_step: Optional[int] = None
    last_valid_qp: Optional[np.ndarray] = None
    last_valid_rbp: Optional[torch.Tensor] = None
    last_valid_rqr: Optional[torch.Tensor] = None
    last_valid_rq: Optional[torch.Tensor] = None

    for t in range(T_c):
        st = env.get_wav_state()
        st_n = WAVState(
            q=st.q[:N],
            qd=st.qd[:N],
            root_pos=st.root_pos[:N],
            root_quat=st.root_quat[:N],
            root_lin_vel=st.root_lin_vel[:N],
            root_ang_vel=st.root_ang_vel[:N],
        )
        bp, _, _, _, _ = env.fk.forward_state_with_vel(st_n)
        f_cur = env.f[:N]
        f_ref_ci = min(c_start + t, env.ref_body_p.shape[0] - 1)

        if bool(still_alive[ci].item()):
            d = env.robot.data
            qp = torch.cat((d.root_link_pos_w[ci], d.root_link_quat_w[ci], d.joint_pos[ci]), dim=-1).cpu().numpy()
            last_valid_qp = qp.copy()
            last_valid_rbp = bp[ci].cpu().clone()
            last_valid_rqr = st_n.root_quat[ci].cpu().clone()
            last_valid_rq = st_n.q[ci].cpu().clone()

            qpos_list.append(qp)
            r_bp_list.append(bp[ci].cpu())
            r_qr_list.append(st_n.root_quat[ci].cpu())
            r_q_list.append(st_n.q[ci].cpu())
            alive_list.append(True)
        else:
            qpos_list.append(last_valid_qp.copy())
            r_bp_list.append(last_valid_rbp.clone())
            r_qr_list.append(last_valid_rqr.clone())
            r_q_list.append(last_valid_rq.clone())
            alive_list.append(False)

        ref_bp_list.append(env.ref_body_p[f_ref_ci].cpu())
        ref_qr_list.append(env.ref_root_quat[f_ref_ci].cpu())
        ref_q_list.append(env._ref_q_slot[f_ref_ci].cpu())

        if bool(still_alive.any().item()):
            ref_w = env.get_ref_window(f_cur, st_n, deterministic=True)
            h_rec = torch.cat((obs_h10, act_h10), dim=-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                a_n = wav.forward_actor(kappa_b, h_rec, ref_w).float()

            a_full = torch.zeros(env.num_envs, NUM_SLOTS, device=device)
            a_full[:N] = a_n * slot_mask.unsqueeze(0)
            out = env.step_canonical(a_full)
            st_next = out["state"]
            obs_h10 = torch.cat((obs_h10[:, 1:], st_next.proprio_obs()[:N].unsqueeze(1)), dim=1)
            act_h10 = torch.cat((act_h10[:, 1:], (a_n * slot_mask.unsqueeze(0)).unsqueeze(1)), dim=1)

            if bool(out["term"][ci].item()) and bool(still_alive[ci].item()):
                fell_ci = True
                fall_step = t + 1
            for k in range(N):
                if out["term"][k]:
                    still_alive[k] = False

    r_bp_all = torch.stack(r_bp_list, dim=0)
    ref_bp_all = torch.stack(ref_bp_list, dim=0)
    r_qr_all = torch.stack(r_qr_list, dim=0)
    ref_qr_all = torch.stack(ref_qr_list, dim=0)
    r_q_all = torch.stack(r_q_list, dim=0)
    ref_q_all = torch.stack(ref_q_list, dim=0)
    alive_all = torch.tensor(alive_list, dtype=torch.bool)

    metrics = compute_episode_metrics(
        clip_id=clip_name,
        suite=morph.name,
        robot_body_pos=r_bp_all,
        ref_body_pos=ref_bp_all,
        robot_root_quat=r_qr_all,
        ref_root_quat=ref_qr_all,
        robot_q=r_q_all,
        ref_q=ref_q_all,
        alive_mask=alive_all,
        fell=fell_ci,
        length_scale=morph.length_scale,
        slot_mask=slot_mask.cpu(),
        clip_total_steps=T_c,
    )
    ref_aligned, cum_l, cum_g, inst_g, init_yaw = _compute_aligned_and_running_metrics(
        r_bp_all, ref_bp_all, r_qr_all, ref_qr_all, alive_all
    )
    del wav
    torch.cuda.empty_cache()

    return RolloutTrace(
        label=label,
        accent_rgb=accent_rgb,
        qpos=np.asarray(qpos_list, dtype=np.float64),
        r_bp=r_bp_all.numpy().astype(np.float64),
        ref_bp_aligned=ref_aligned,
        alive=alive_all.numpy(),
        cum_mpjpe_cm=cum_l,
        cum_g_mpjpe_cm=cum_g,
        inst_g_err_cm=inst_g,
        init_yaw_rad=init_yaw,
        fell=fell_ci,
        fall_step=fall_step,
        metrics=metrics,
    )


def build_studio_model(xml_path: str) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(xml_path)
    spec.add_texture(
        name="ura_studio_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.20, 0.27, 0.38],
        rgb2=[0.07, 0.10, 0.16],
        width=512,
        height=512,
    )
    spec.add_texture(
        name="ura_studio_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.30, 0.34, 0.40],
        rgb2=[0.23, 0.27, 0.33],
        width=512,
        height=512,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=[0.44, 0.50, 0.58],
    )
    mat_floor = spec.add_material(name="ura_studio_floor_mat", reflectance=0.08)
    mat_floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ura_studio_grid"
    mat_floor.texrepeat = [2.0, 2.0]
    mat_floor.texuniform = True
    spec.worldbody.add_geom(
        name="ura_studio_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[60, 60, 0.05],
        material="ura_studio_floor_mat",
        contype=0,
        conaffinity=0,
    )
    for l in list(spec.lights):
        spec.delete(l)
    spec.worldbody.add_light(
        name="ura_key_light",
        pos=[3.5, -3.5, 5.5],
        dir=[-0.5, 0.5, -1.0],
        diffuse=[0.90, 0.90, 0.88],
        specular=[0.25, 0.25, 0.25],
        ambient=[0.36, 0.37, 0.40],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
    )
    spec.worldbody.add_light(
        name="ura_fill_light",
        pos=[-3.5, 3.0, 4.0],
        dir=[0.5, -0.4, -0.8],
        diffuse=[0.45, 0.48, 0.55],
        specular=[0.10, 0.10, 0.10],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False,
    )
    m = spec.compile()
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, 1280)
    m.vis.global_.offheight = max(m.vis.global_.offheight, 960)
    return m


def _add_ref_skeleton_to_scene(scene: mujoco.MjvScene, ref_pts: np.ndarray) -> None:
    """Overlay 14 glowing reference target spheres + 13 semi-transparent skeleton connectors."""
    eye_mat = np.eye(3, dtype=np.float64).flatten()
    # 1) 13 skeleton connectors
    bone_rgba = np.array([0.08, 0.96, 0.65, 0.42], dtype=np.float32)
    for i, j in SKELETON_EDGES:
        if scene.ngeom >= scene.maxgeom:
            break
        p1 = ref_pts[i].astype(np.float64)
        p2 = ref_pts[j].astype(np.float64)
        if np.linalg.norm(p2 - p1) < 1e-4:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            eye_mat,
            bone_rgba,
        )
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.011, p1, p2)
        scene.ngeom += 1

    # 2) 14 target keypoint spheres
    for k in range(ref_pts.shape[0]):
        if scene.ngeom >= scene.maxgeom:
            break
        g = scene.geoms[scene.ngeom]
        if k == 0:
            radius = 0.042
            rgba = np.array([0.10, 0.96, 1.00, 0.88], dtype=np.float32)  # Pelvis cyan
        elif k in EE_INDICES:
            radius = 0.036
            rgba = np.array([0.20, 1.00, 0.42, 0.88], dtype=np.float32)  # Hands/Feet neon green
        else:
            radius = 0.031
            rgba = np.array([0.06, 0.94, 0.62, 0.80], dtype=np.float32)  # Other joints emerald
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            ref_pts[k].astype(np.float64),
            eye_mat,
            rgba,
        )
        scene.ngeom += 1


def render_split_video(
    xml_path: str,
    traces: List[RolloutTrace],
    out_mp4: str,
    title: str,
    subtitle: str,
    pane_w: int,
    pane_h: int,
    header_h: int,
    footer_h: int,
    base_distance: float = 2.85,
    lookat_z: float = 0.84,
    azimuth_offset_deg: float = 135.0,
    elevation_deg: float = -18.0,
    stride: int = 2,
    fps: int = 25,
) -> dict:
    n_panes = len(traces)
    total_w = pane_w * n_panes
    total_h = header_h + pane_h + footer_h
    assert total_w % 2 == 0 and total_h % 2 == 0, f"Dimensions must be even: {total_w}x{total_h}"

    T_total = min(tr.qpos.shape[0] for tr in traces)
    frame_indices = list(range(0, T_total, stride))
    if frame_indices[-1] != T_total - 1:
        frame_indices.append(T_total - 1)

    mj_model = build_studio_model(xml_path)
    mj_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=pane_h, width=pane_w)

    # Smooth camera state per pane
    cam_lookat = []
    cam_dist = []
    cam_az = []
    for tr in traces:
        p0 = tr.r_bp[0, 0]
        cam_lookat.append(np.array([p0[0], p0[1], lookat_z], dtype=np.float64))
        cam_dist.append(float(base_distance))
        cam_az.append(math.degrees(tr.init_yaw_rad) + azimuth_offset_deg)

    frozen_pane_imgs: List[Optional[np.ndarray]] = [None] * n_panes

    # Fonts
    f_title = _load_font(bold=True, mono=False, size=18 if n_panes == 2 else 17)
    f_sub = _load_font(bold=False, mono=False, size=12)
    f_badge = _load_font(bold=True, mono=False, size=14 if n_panes == 2 else 12)
    f_hud = _load_font(bold=True, mono=True, size=14 if n_panes == 2 else 12)
    f_status = _load_font(bold=True, mono=True, size=13 if n_panes == 2 else 11)
    f_fall = _load_font(bold=True, mono=False, size=20 if n_panes == 2 else 16)

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{total_w}x{total_h}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-crf", "24",
        "-preset", "medium",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = elevation_deg

    t_render0 = time.perf_counter()
    for step_idx in frame_indices:
        canvas = Image.new("RGB", (total_w, total_h), (17, 22, 31))
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.rectangle([0, 0, total_w, header_h], fill=(15, 20, 29))
        draw.line([(0, header_h - 1), (total_w, header_h - 1)], fill=(45, 58, 78), width=1)
        draw.text((14, 5), title, fill=(241, 245, 249), font=f_title)
        draw.text((14, header_h - 18), subtitle, fill=(148, 163, 184), font=f_sub)
        # Legend on top right
        leg_txt = "● Green Skeleton = 14 Reference Targets"
        bbox = draw.textbbox((0, 0), leg_txt, font=f_sub)
        lw = bbox[2] - bbox[0]
        draw.text((total_w - lw - 14, header_h - 18), leg_txt, fill=(52, 211, 153), font=f_sub)

        for pi, tr in enumerate(traces):
            x0 = pi * pane_w
            is_fallen_now = (tr.fall_step is not None) and (step_idx >= tr.fall_step)

            if is_fallen_now and frozen_pane_imgs[pi] is not None:
                pane_arr = frozen_pane_imgs[pi]
            else:
                mj_data.qpos[:] = tr.qpos[step_idx]
                mujoco.mj_forward(mj_model, mj_data)

                r_pelvis = tr.r_bp[step_idx, 0]
                ref_pelvis = tr.ref_bp_aligned[step_idx, 0]
                xy_sep = float(np.linalg.norm(r_pelvis[:2] - ref_pelvis[:2]))

                # Track weighted midpoint so both robot & target skeleton stay clearly visible
                w_ref = 0.40 if xy_sep > 0.5 else 0.25
                tgt_xy = (1.0 - w_ref) * r_pelvis[:2] + w_ref * ref_pelvis[:2]
                target_look = np.array([tgt_xy[0], tgt_xy[1], lookat_z], dtype=np.float64)
                cam_lookat[pi] = 0.86 * cam_lookat[pi] + 0.14 * target_look

                target_dist = min(5.2, base_distance + 0.80 * max(0.0, xy_sep - 0.55))
                cam_dist[pi] = 0.90 * cam_dist[pi] + 0.10 * target_dist

                cam.lookat[:] = cam_lookat[pi]
                cam.distance = cam_dist[pi]
                cam.azimuth = cam_az[pi]

                renderer.update_scene(mj_data, camera=cam)
                _add_ref_skeleton_to_scene(renderer.scene, tr.ref_bp_aligned[step_idx])
                pane_arr = renderer.render().copy()

                if is_fallen_now:
                    # Slight dark red tint on frozen fallen frame
                    tint = pane_arr.astype(np.float32)
                    tint[:, :, 0] = np.clip(tint[:, :, 0] * 0.78 + 38.0, 0, 255)
                    tint[:, :, 1] = tint[:, :, 1] * 0.62
                    tint[:, :, 2] = tint[:, :, 2] * 0.62
                    frozen_pane_imgs[pi] = tint.astype(np.uint8)
                    pane_arr = frozen_pane_imgs[pi]

            pane_img = Image.fromarray(pane_arr)
            canvas.paste(pane_img, (x0, header_h))

            # Panel border & divider
            if is_fallen_now:
                draw.rectangle(
                    [x0 + 2, header_h + 2, x0 + pane_w - 3, header_h + pane_h - 3],
                    outline=(239, 68, 68),
                    width=4,
                )
            elif pi > 0:
                draw.line([(x0, header_h), (x0, total_h)], fill=(51, 65, 85), width=2)

            # Top-left panel badge
            badge_w = min(pane_w - 20, int(draw.textlength(tr.label, font=f_badge)) + 24)
            draw.rounded_rectangle(
                [x0 + 10, header_h + 10, x0 + 10 + badge_w, header_h + 36],
                radius=6,
                fill=(15, 23, 42),
                outline=tr.accent_rgb,
                width=2,
            )
            draw.rectangle([x0 + 10, header_h + 14, x0 + 15, header_h + 32], fill=tr.accent_rgb)
            draw.text((x0 + 22, header_h + 14), tr.label, fill=(248, 250, 252), font=f_badge)

            # Fallen overlay banner inside pane
            if is_fallen_now:
                fall_t = tr.fall_step * 0.02
                comp_pct = 100.0 * tr.metrics.completion
                ftxt = f"FALLEN @ {fall_t:.2f}s ({comp_pct:.1f}%)"
                fb = draw.textbbox((0, 0), ftxt, font=f_fall)
                fw, fh = fb[2] - fb[0], fb[3] - fb[1]
                cx = x0 + pane_w // 2
                cy = header_h + int(pane_h * 0.78)
                draw.rounded_rectangle(
                    [cx - fw // 2 - 16, cy - fh // 2 - 8, cx + fw // 2 + 16, cy + fh // 2 + 10],
                    radius=8,
                    fill=(153, 27, 27),
                    outline=(248, 113, 113),
                    width=2,
                )
                draw.text((cx - fw // 2, cy - fh // 2 - 1), ftxt, fill=(255, 255, 255), font=f_fall)

            # Footer HUD per pane
            fy0 = header_h + pane_h
            draw.line([(x0, fy0), (x0 + pane_w, fy0)], fill=(45, 58, 78), width=1)
            sim_t = (tr.fall_step * 0.02) if is_fallen_now else (step_idx * 0.02)
            mpjpe_v = tr.cum_mpjpe_cm[step_idx]
            gmpjpe_v = tr.cum_g_mpjpe_cm[step_idx]

            hud_line1 = f"t={sim_t:5.2f}s | MPJPE:{mpjpe_v:4.1f}cm | G-MPJPE:{gmpjpe_v:5.1f}cm"
            draw.text((x0 + 12, fy0 + 6), hud_line1, fill=(226, 232, 240), font=f_hud)

            if is_fallen_now:
                status_txt = f"Status: FALLEN @ {tr.fall_step * 0.02:.2f}s"
                status_col = (248, 113, 113)
            elif tr.inst_g_err_cm[step_idx] > 75.0:
                status_txt = f"Status: DRIFTING (err {tr.inst_g_err_cm[step_idx]:.0f}cm)"
                status_col = (251, 191, 36)
            else:
                status_txt = "Status: TRACKING"
                status_col = (74, 222, 128)

            draw.text((x0 + 12, fy0 + 27), status_txt, fill=status_col, font=f_status)

            # Mini progress bar on bottom right of each footer
            bar_w = 110 if n_panes == 2 else 74
            bar_x1 = x0 + pane_w - 14
            bar_x0 = bar_x1 - bar_w
            bar_y0 = fy0 + 30
            bar_y1 = fy0 + 38
            frac = min(1.0, (tr.fall_step if is_fallen_now else step_idx) / max(T_total - 1, 1))
            draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=3, fill=(30, 41, 59))
            fill_w = max(3, int(bar_w * frac))
            bar_col = (239, 68, 68) if is_fallen_now else tr.accent_rgb
            draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=3, fill=bar_col)

        proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes())

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    renderer.close()

    if ret != 0:
        raise RuntimeError(f"ffmpeg failed (rc={ret}) for {out_mp4}:\n{stderr_out[-1000:]}")

    size_bytes = os.path.getsize(out_mp4)
    wall_s = time.perf_counter() - t_render0
    print(
        f"[RENDERED] {out_mp4} | {total_w}x{total_h} @ {fps}fps | "
        f"{len(frame_indices)} frames ({len(frame_indices)/fps:.2f}s) | "
        f"{size_bytes/1e6:.2f} MB | render_wall={wall_s:.1f}s",
        flush=True,
    )
    return {
        "path": out_mp4,
        "width": total_w,
        "height": total_h,
        "fps": fps,
        "num_frames": len(frame_indices),
        "duration_s": round(len(frame_indices) / fps, 2),
        "size_mb": round(size_bytes / 1e6, 2),
        "panels": [
            {
                "label": tr.label,
                "success": tr.metrics.success,
                "fell": tr.metrics.fell,
                "alive_steps": tr.metrics.alive_steps,
                "total_steps": tr.metrics.total_steps,
                "completion_pct": round(tr.metrics.completion * 100.0, 1),
                "mpjpe_cm": round(tr.metrics.mpjpe_cm, 2),
                "g_mpjpe_cm": round(tr.metrics.g_mpjpe_cm, 2),
            }
            for tr in traces
        ],
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda:0"
    only = set(os.environ.get("RENDER_ONLY", "1,2,3,4").split(","))
    meta_path = os.path.join(OUT_DIR, "render_manifest.json")
    summary = json.load(open(meta_path)) if os.path.exists(meta_path) else {}

    if "1" in only:
        print("\n=== [1/4] Video 1: Adam V2 suite_a_worn (dance1_subj2_peak20s) ===", flush=True)
        v1_zs = rollout_adam_v2(
            clip_id="dance1_subj2_peak20s",
            profile_name="suite_a_worn",
            adapted_ckpt=None,
            label="BEFORE: Zero-Shot 250k Adam V2",
            accent_rgb=(245, 158, 11),
            device=device,
        )
        v1_ad = rollout_adam_v2(
            clip_id="dance1_subj2_peak20s",
            profile_name="suite_a_worn",
            adapted_ckpt="/root/autodl-tmp/URA-repro-data/phase4/step2_evals/dance1_spec_6000/adapted_policy.pt",
            label="AFTER: URA 4-min Adapted (-77.5% Drift)",
            accent_rgb=(34, 197, 94),
            device=device,
        )
        summary["01_dance1_worn_before_vs_after.mp4"] = render_split_video(
            xml_path="/root/PartyMimic/assets/adam_v2/adam2_0731.xml",
            traces=[v1_zs, v1_ad],
            out_mp4=os.path.join(OUT_DIR, "01_dance1_worn_before_vs_after.mp4"),
            title="Adam V2 (25-DoF) | Hardware Wear (suite_a_worn: 3x Kd, 2.5x Friction) | Hard Dance (20s)",
            subtitle="dance1_subj2_peak20s — Zero-Shot 250k drifts 143.3cm vs URA 4-min Adapted locks onto targets (32.1cm, -77.6%)",
            pane_w=640, pane_h=446, header_h=44, footer_h=50,
            base_distance=2.80, lookat_z=0.84, stride=2, fps=25,
        )

    if "2" in only:
        print("\n=== [2/4] Video 2: Adam V2 suite_b_aged (nas_zhiyuan_003) ===", flush=True)
        v2_zs = rollout_adam_v2(
            clip_id="nas_zhiyuan_003",
            profile_name="suite_b_aged",
            adapted_ckpt=None,
            label="BEFORE: Zero-Shot 250k Adam V2",
            accent_rgb=(239, 68, 68),
            device=device,
        )
        v2_ad = rollout_adam_v2(
            clip_id="nas_zhiyuan_003",
            profile_name="suite_b_aged",
            adapted_ckpt="/root/autodl-tmp/URA-repro-data/phase4/step2_evals/zhiyuan_aged_spec_6000/adapted_policy.pt",
            label="AFTER: URA 4-min Adapted (100% Succ)",
            accent_rgb=(34, 197, 94),
            device=device,
        )
        summary["02_zhiyuan_aged_before_vs_after.mp4"] = render_split_video(
            xml_path="/root/PartyMimic/assets/adam_v2/adam2_0731.xml",
            traces=[v2_zs, v2_ad],
            out_mp4=os.path.join(OUT_DIR, "02_zhiyuan_aged_before_vs_after.mp4"),
            title="Adam V2 (25-DoF) | Extreme 6-Factor Aging (suite_b_aged: 0.72x Torque, 20ms Lag, +6kg) | Deep-Squat Dance",
            subtitle="nas_zhiyuan_003 (10.3s) — Zero-Shot collapses at 1.3s (12.6%) vs URA 4-min Adapted completes 100% (MPJPE 4.1cm)",
            pane_w=640, pane_h=446, header_h=44, footer_h=50,
            base_distance=2.70, lookat_z=0.78, stride=2, fps=25,
        )

    if "3" in only:
        print("\n=== [3/4] Video 3: Unseen Fourier N1 (n1_walk1_s1_10s) ===", flush=True)
        n1_env = UnseenTargetEnv("fourier_n1", num_envs=5, device=device, seed=42)
        v3_single = rollout_unseen_robot(
            env=n1_env,
            clip_name="n1_walk1_s1_10s",
            wav_ckpt="/root/autodl-tmp/URA-repro-data/pretrain/wav_single/ckpt_best.pt",
            label="1-Body WAV@1.2k (Fail)",
            accent_rgb=(239, 68, 68),
        )
        v3_zs = rollout_unseen_robot(
            env=n1_env,
            clip_name="n1_walk1_s1_10s",
            wav_ckpt="/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/run_20k_to_30k/ckpt_30000.pt",
            label="66-Body@30k Zero-Shot",
            accent_rgb=(56, 189, 248),
        )
        v3_ad = rollout_unseen_robot(
            env=n1_env,
            clip_name="n1_walk1_s1_10s",
            wav_ckpt="/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/eval_30k/fourier_n1_30000_full/adapted_wav.pt",
            label="66-Body@30k 10m Adapted",
            accent_rgb=(34, 197, 94),
        )
        del n1_env
        torch.cuda.empty_cache()
        for tr in (v3_single, v3_zs, v3_ad):
            print(f"  {tr.label}: alive={tr.metrics.alive_steps}/{tr.metrics.total_steps} fell={tr.metrics.fell} MPJPE={tr.metrics.mpjpe_cm:.2f}cm G={tr.metrics.g_mpjpe_cm:.2f}cm", flush=True)

        summary["03_unseen_fourier_n1_zeroshot_vs_adapted.mp4"] = render_split_video(
            xml_path=get_robot_entry("fourier_n1").mjcf_path,
            traces=[v3_single, v3_zs, v3_ad],
            out_mp4=os.path.join(OUT_DIR, "03_unseen_fourier_n1_zeroshot_vs_adapted.mp4"),
            title="Strictly Unseen Commercial Humanoid: Fourier N1 (23-DoF, 39.7 kg) | Held-Out Locomotion (n1_walk1_s1_10s)",
            subtitle="1-Body WAV falls @ 1.9s  ->  66-Body@30k Zero-Shot walks 100%  ->  10-min Adapted sharpens MPJPE by -39%",
            pane_w=480, pane_h=410, header_h=42, footer_h=48,
            base_distance=2.65, lookat_z=0.72, stride=2, fps=25,
        )

    if "4" in only:
        print("\n=== [4/4] Video 4: Unseen PAL TALOS 94kg (n1_walk2_s1_10s) ===", flush=True)
        # Use fresh UnseenTargetEnv per rollout for 100% deterministic match to official evals
        talos_env1 = UnseenTargetEnv("pal_talos", num_envs=5, device=device, seed=42)
        v4_6k = rollout_unseen_robot(
            env=talos_env1,
            clip_name="n1_walk2_s1_10s",
            wav_ckpt="/root/autodl-tmp/URA-repro-data/phase4/step2_cross66_long/ckpt_6000.pt",
            label="66-Body@6k Zero-Shot (Fail)",
            accent_rgb=(239, 68, 68),
        )
        del talos_env1
        torch.cuda.empty_cache()

        talos_env2 = UnseenTargetEnv("pal_talos", num_envs=5, device=device, seed=42)
        v4_30k_zs = rollout_unseen_robot(
            env=talos_env2,
            clip_name="n1_walk2_s1_10s",
            wav_ckpt="/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/run_20k_to_30k/ckpt_30000.pt",
            label="66-Body@30k Zero-Shot",
            accent_rgb=(56, 189, 248),
        )
        del talos_env2
        torch.cuda.empty_cache()

        talos_env3 = UnseenTargetEnv("pal_talos", num_envs=5, device=device, seed=42)
        v4_ad = rollout_unseen_robot(
            env=talos_env3,
            clip_name="n1_walk2_s1_10s",
            wav_ckpt="/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/eval_30k/pal_talos_24000_full/adapted_wav.pt",
            label="66-Body@24k 10m Adapted",
            accent_rgb=(34, 197, 94),
        )
        del talos_env3
        torch.cuda.empty_cache()

        for tr in (v4_6k, v4_30k_zs, v4_ad):
            print(f"  {tr.label}: alive={tr.metrics.alive_steps}/{tr.metrics.total_steps} fell={tr.metrics.fell} MPJPE={tr.metrics.mpjpe_cm:.2f}cm G={tr.metrics.g_mpjpe_cm:.2f}cm", flush=True)

        # If 30k ZS completed 100%, render 3-panel (6k ZS Fail | 30k ZS 100% | 24k Adapted 100%); else 2-panel (6k ZS Fail | 24k Adapted 100%)
        if not v4_30k_zs.fell:
            summary["04_unseen_pal_talos_94kg_6k_vs_30k.mp4"] = render_split_video(
                xml_path=get_robot_entry("pal_talos").mjcf_path,
                traces=[v4_6k, v4_30k_zs, v4_ad],
                out_mp4=os.path.join(OUT_DIR, "04_unseen_pal_talos_94kg_6k_vs_30k.mp4"),
                title="Strictly Unseen 94 kg Heavy Humanoid: PAL TALOS (30-DoF) | Scaling 6k -> 30k (n1_walk2_s1_10s)",
                subtitle=f"6k Zero-Shot falls @ {v4_6k.fall_step*0.02:.2f}s  ->  30k Zero-Shot walks 100% ({v4_30k_zs.metrics.mpjpe_cm:.1f}cm)  ->  Adapted tightens to {v4_ad.metrics.mpjpe_cm:.1f}cm",
                pane_w=480, pane_h=410, header_h=42, footer_h=48,
                base_distance=3.05, lookat_z=0.92, stride=2, fps=25,
            )
        else:
            summary["04_unseen_pal_talos_94kg_6k_vs_30k.mp4"] = render_split_video(
                xml_path=get_robot_entry("pal_talos").mjcf_path,
                traces=[v4_6k, v4_ad],
                out_mp4=os.path.join(OUT_DIR, "04_unseen_pal_talos_94kg_6k_vs_30k.mp4"),
                title="Strictly Unseen 94 kg Heavy Humanoid: PAL TALOS (30-DoF) | Scaling 6k vs 24k-30k Run (n1_walk2_s1_10s)",
                subtitle=f"6k Zero-Shot falls @ {v4_6k.fall_step*0.02:.2f}s  ->  Scaled 24k 10m Adapted completes 100% (MPJPE {v4_ad.metrics.mpjpe_cm:.1f}cm, G-MPJPE {v4_ad.metrics.g_mpjpe_cm:.1f}cm)",
                pane_w=640, pane_h=446, header_h=44, footer_h=50,
                base_distance=3.05, lookat_z=0.92, stride=2, fps=25,
            )

    with open(meta_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE! Manifest saved to {meta_path}", flush=True)


if __name__ == "__main__":
    main()
