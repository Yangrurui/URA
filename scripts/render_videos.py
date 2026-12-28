#!/usr/bin/env python3
"""Render 4 publication-grade split-screen comparison MP4 videos from real verified URA checkpoints.

Inputs are read-only. Set URA_RENDER_DIR to direct the videos to a separate run.
"""
from __future__ import annotations

import json
import math
import os
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ura.paths import PATHS, ensure_partymimic_on_path

ensure_partymimic_on_path()

try:
    import warp as wp
    if hasattr(wp, "LOG_WARNING"):
        wp.config.log_level = wp.LOG_WARNING
except ImportError:
    pass

from scripts.run_step3_unseen_policy import UnseenTargetEnv, trace_unseen
from ura.bench.evaluation import trace_blackbox
from ura.bench.clips import SUITES
from ura.bench.metrics import (
    EpisodeMetrics,
    compute_episode_metrics,
    tracking_errors,
)
from ura.bench.mismatch_env import PARTYMIMIC_CKPT_250K, BlackBoxTargetEnv
from ura.interfaces import canonical_to_native
from ura.model import PartyMimicExternalBridge, WAVTransformer
from ura.zoo.registry import get_robot_entry

OUT_DIR = str(PATHS.render_dir)
FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()


def get_clip_by_id(cid):
    return {clip.clip_id: clip for clip in SUITES["all_20"]}[cid]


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
    aligned, global_err, local_err, yaw, _ = tracking_errors(r_bp, ref_bp, r_quat, ref_quat)
    global_cm = (global_err.mean(-1) * 100).numpy()
    local_cm = (local_err[:, 1:].mean(-1) * 100).numpy()
    active = alive.numpy()
    counts = active.cumsum().clip(min=1)

    def running(values):
        return np.where(active, values, 0).cumsum(dtype=np.float64) / counts

    return aligned.double().numpy(), running(local_cm), running(global_cm), global_cm, float(yaw[0])


def _video_trace(env, trace, lane, suite, label, color, ref_quat):
    """Use the scored trajectory. Freeze a fallen robot while reference time advances."""
    length = trace.lengths[lane] - 1
    ref, morph = env.reference, env.morph
    position, rotation, joints, frame, mask = (torch.stack(c)[:, lane] for c in zip(*trace.snapshots))
    steps = int(mask.sum())
    ticks = torch.arange(length, device=env.device)
    indices = ticks.clamp_max(steps-1)
    pos, quat, q = position[indices], rotation[indices], joints[indices]
    qpos = torch.cat((pos, quat, canonical_to_native(q, morph.native_to_slot)), -1)
    frames = frame[0] + ticks
    bp, _, _ = env.fk(pos, quat, q)
    columns = bp, ref.positions[frames], quat, ref_quat[frames], q, ref.joints[frames], ticks < steps
    data = tuple(x.cpu() for x in columns)
    fell = bool(trace.fell[lane])
    metrics = compute_episode_metrics(trace.names[lane], suite, *data, fell, morph.length_scale,
                                      morph.slot_mask.cpu(), length)
    aligned, local, global_err, instant, yaw = _compute_aligned_and_running_metrics(*data[:4], data[-1])
    return RolloutTrace(
        label=label, accent_rgb=color, qpos=qpos.cpu().double().numpy(), r_bp=data[0].double().numpy(),
        ref_bp_aligned=aligned, alive=data[-1].numpy(), cum_mpjpe_cm=local, cum_g_mpjpe_cm=global_err,
        inst_g_err_cm=instant, init_yaw_rad=yaw, fell=fell, fall_step=steps if fell else None, metrics=metrics,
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

    trace = trace_blackbox(env, lambda h, out: policy(h, out.pm_goal), "pm_raw")
    return _video_trace(env, trace, 0, profile_name, label, accent_rgb, env.reference.quaternions[:, 0])


def _load_wav(ckpt_path: str, device: str) -> WAVTransformer:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    return WAVTransformer.from_checkpoint(ck, device).eval()


@torch.no_grad()
def rollout_unseen_robot(
    env: UnseenTargetEnv,
    clip_name: str,
    wav_ckpt: str,
    label: str,
    accent_rgb: Tuple[int, int, int],
    use_bf16: bool = True,
) -> RolloutTrace:
    wav = _load_wav(wav_ckpt, env.device)
    trace = trace_unseen(wav, env, use_bf16)
    lane = env.clip_names.index(clip_name)
    return _video_trace(env, trace, lane, env.morph.name, label, accent_rgb, env.ref_root_quat)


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


def _encode_mp4(destination, width, height, fps, frames):
    """A failed frame or encoder must never replace a complete video."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    def write_frames(stream):
        count = 0
        for count, frame in enumerate(frames, 1):
            if len(frame) != width * height * 3:
                raise ValueError(f"Invalid RGB frame {count}")
            stream.write(frame)
        if not count:
            raise ValueError("No video frames")

    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / "output.mp4"
        cmd = [
            FFMPEG_BIN, "-v", "error", "-f", "rawvideo", "-s", f"{width}x{height}", "-pix_fmt", "rgb24",
            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-crf", "24", "-preset", "medium", str(staged),
        ]
        log = Path(work) / "encoder.log"
        with log.open("wb") as errors, subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=errors) as proc:
            write_frames(proc.stdin)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg exited with {proc.returncode} for {path}\n{log.read_text(errors='replace')[-1000:]}")
        staged.replace(path)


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

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.elevation = elevation_deg

    def draw_frame(step_idx):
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

        return canvas.tobytes()

    t_render0 = time.perf_counter()
    with closing(mujoco.Renderer(mj_model, height=pane_h, width=pane_w)) as renderer:
        _encode_mp4(out_mp4, total_w, total_h, fps, map(draw_frame, frame_indices))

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


DATA = PATHS.data_root
SCALE = DATA / "phase5_1a_scale30k"
ADAPTED = (34, 197, 94)
BASELINE = (239, 68, 68)
ZERO = (56, 189, 248)
ADAM_VIDEOS = {
    "1": ("01_dance1_worn_before_vs_after.mp4", "dance1_subj2_peak20s", "suite_a_worn",
          "dance1_spec_6000", "Hardware wear", 2.80, 0.84, (245, 158, 11)),
    "2": ("02_zhiyuan_aged_before_vs_after.mp4", "nas_zhiyuan_003", "suite_b_aged",
          "zhiyuan_aged_spec_6000", "Six-factor aging", 2.70, 0.78, BASELINE),
}
UNSEEN_VIDEOS = {
    "3": ("03_unseen_fourier_n1_zeroshot_vs_adapted.mp4", "fourier_n1", "n1_walk1_s1_10s", 2.65, .72,
          "1-Body WAV@1.2k", DATA / "pretrain/wav_single/ckpt_best.pt", 30000),
    "4": ("04_unseen_pal_talos_94kg_6k_vs_30k.mp4", "pal_talos", "n1_walk2_s1_10s", 3.05, .92,
          "66-Body@6k Zero-Shot", DATA / "phase4/step2_cross66_long/ckpt_6000.pt", 24000),
}


def _export(filename, xml, traces, title, distance, height):
    # Display the measured trial, including failed trials, instead of hard-coded paper statistics.
    subtitle = "   |   ".join(
        f"{tr.metrics.completion:.1%} complete, MPJPE {tr.metrics.mpjpe_cm:.2f} cm, G-MPJPE {tr.metrics.g_mpjpe_cm:.2f} cm"
        for tr in traces
    )
    layout = (640, 446, 44, 50) if len(traces) == 2 else (480, 410, 42, 48)
    return render_split_video(str(xml), traces, os.path.join(OUT_DIR, filename), title, subtitle,
                              *layout, base_distance=distance, lookat_z=height)


def _unseen_panels(robot, clip, label, path, upd):
    jobs = [
        (path, label, BASELINE),
        (SCALE / "run_20k_to_30k/ckpt_30000.pt", "66-Body@30k Zero-Shot", ZERO),
        (SCALE / f"eval_30k/{robot}_{upd}_full/adapted_wav.pt", f"66-Body@{upd//1000}k 10m Adapted", ADAPTED),
    ]
    traces = []
    with ExitStack() as stack:
        shared = None
        if robot == "fourier_n1":
            shared = stack.enter_context(closing(UnseenTargetEnv(robot, 5, seed=42, packed=True)))
        for ckpt, name, color in jobs:
            with ExitStack() as trial:
                env = shared or trial.enter_context(closing(UnseenTargetEnv(robot, 5, seed=42, packed=True)))
                traces.append(rollout_unseen_robot(env, clip, str(ckpt), name, color))
    if robot == "pal_talos" and traces[1].fell:
        del traces[1]  # Preserve the existing two-panel fallback.
    return traces


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    only = set(os.environ.get("RENDER_ONLY", "1,2,3,4").split(","))
    meta_path = Path(OUT_DIR) / "render_manifest.json"
    summary = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for key, (filename, clip, profile, run, title, distance, height, color) in ADAM_VIDEOS.items():
        if key not in only:
            continue
        checkpoint = DATA / f"phase4/step2_evals/{run}/adapted_policy.pt"
        traces = [
            rollout_adam_v2(clip, profile, None, "BEFORE: Zero-Shot 250k Adam V2", color),
            rollout_adam_v2(clip, profile, str(checkpoint), "AFTER: URA 4-min Adapted", ADAPTED),
        ]
        xml = str(PATHS.adam_v2_mjcf)
        summary[filename] = _export(filename, xml, traces, f"Adam V2 | {title} | {clip}", distance, height)
    for key, (filename, robot, clip, distance, height, label, path, upd) in UNSEEN_VIDEOS.items():
        if key not in only:
            continue
        entry = get_robot_entry(robot)
        traces = _unseen_panels(robot, clip, label, path, upd)
        title = f"Unseen {entry.model_name} ({entry.mass:.1f} kg) | {clip}"
        summary[filename] = _export(filename, entry.mjcf_path, traces, title, distance, height)
    meta_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
