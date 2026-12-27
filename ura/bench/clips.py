"""Benchmark motion suites (Hard-Dance 5, Agile 5, Held-Out 10) from adam_v2_avatar_v1_velfix."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Sequence

import numpy as np

if "/root/PartyMimic/src" not in sys.path:
    sys.path.insert(0, "/root/PartyMimic/src")

CLIPS_ROOT: str = "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips"


@dataclass(frozen=True)
class ClipSpec:
    clip_id: str
    suite: str
    filename: str  # basename inside CLIPS_ROOT (without or with .npz)
    start_frame: int = 0
    end_frame: int | None = None
    description: str = ""

    @property
    def path(self) -> str:
        fn = self.filename if self.filename.endswith(".npz") else f"{self.filename}.npz"
        return os.path.join(CLIPS_ROOT, fn)


# 1) Hard-Dance Suite (5 high-difficulty dances; peak 20s windows for ultra-long LAFAN dances)
HARD_DANCE_CLIPS: tuple[ClipSpec, ...] = (
    ClipSpec(
        clip_id="dance1_subj2_peak20s",
        suite="hard_dance",
        filename="lafan1_extra__dance1_subject2.npz",
        start_frame=3211,
        end_frame=4211,
        description="LAFAN1 dance1_subject2 peak 20s window (avg dq_rms=2.72, deep squats & fast spins)",
    ),
    ClipSpec(
        clip_id="dance2_subj2_peak20s",
        suite="hard_dance",
        filename="lafan1_extra__dance2_subject2.npz",
        start_frame=2402,
        end_frame=3402,
        description="LAFAN1 dance2_subject2 peak 20s window (avg dq_rms=2.39, rhythmic choreography)",
    ),
    ClipSpec(
        clip_id="nas_wubot_013",
        suite="hard_dance",
        filename="nas_mocap__wuBOT_take_013_B_retargeted.npz",
        start_frame=0,
        end_frame=None,
        description="NAS MoCap wuBOT martial dance (18.5s, rw95=4.78 rad/s, strong DR sensitivity)",
    ),
    ClipSpec(
        clip_id="nas_zhiyuan_003",
        suite="hard_dance",
        filename="nas_mocap__zhiyuan_take_003_B_retargeted.npz",
        start_frame=0,
        end_frame=None,
        description="NAS MoCap zhiyuan deep-squat dance (10.3s, dz=0.56m, largest clean->DR drop -11.3 pts)",
    ),
    ClipSpec(
        clip_id="nas_t800_007",
        suite="hard_dance",
        filename="nas_mocap__T800_take_007_B_retargeted.npz",
        start_frame=0,
        end_frame=None,
        description="NAS MoCap T800 high-speed spin combat dance (10.3s, rw95=6.07 rad/s)",
    ),
)

# Full-length variant of Hard-Dance for long-horizon global drift evaluation
HARD_DANCE_FULL_CLIPS: tuple[ClipSpec, ...] = (
    ClipSpec(
        clip_id="dance1_subj2_full",
        suite="hard_dance_full",
        filename="lafan1_extra__dance1_subject2.npz",
        start_frame=0,
        end_frame=None,
        description="Full 131.5s LAFAN1 dance1_subject2",
    ),
    ClipSpec(
        clip_id="dance2_subj2_full",
        suite="hard_dance_full",
        filename="lafan1_extra__dance2_subject2.npz",
        start_frame=0,
        end_frame=None,
        description="Full 225.7s LAFAN1 dance2_subject2",
    ),
    HARD_DANCE_CLIPS[2],
    HARD_DANCE_CLIPS[3],
    HARD_DANCE_CLIPS[4],
)

# 2) Agile Suite (5 high-dynamic agile motions: jumps, fight/sports, 270 spin, burpee, sprint)
AGILE_CLIPS: tuple[ClipSpec, ...] = (
    ClipSpec(
        clip_id="lafan_jumps1_s1",
        suite="agile",
        filename="lafan1__jumps1_subject1__be0eb79fbef7__92-12223__clean_11042_11542.npz",
        start_frame=0,
        end_frame=None,
        description="LAFAN1 airborne jumps & rapid turns (10.0s, rw95=8.91 rad/s, vz=2.03 m/s)",
    ),
    ClipSpec(
        clip_id="lafan_fight_s1_peak20s",
        suite="agile",
        filename="lafan1_extra__fightAndSports1_subject1.npz",
        start_frame=2598,
        end_frame=3598,
        description="LAFAN1 fightAndSports1 peak 20s window (avg dq_rms=2.05, punches/kicks/leaps)",
    ),
    ClipSpec(
        clip_id="bones_spin270_012",
        suite="agile",
        filename="bones_seed__jog_avoid_bump_spin_270_R_012__A186.npz",
        start_frame=0,
        end_frame=None,
        description="Jog + 270 deg abrupt avoidance spin (6.0s, dq_rms=2.18, rw95=7.69 rad/s)",
    ),
    ClipSpec(
        clip_id="bones_burpee_002",
        suite="agile",
        filename="bones_seed_sports__burpee_002__A359.npz",
        start_frame=0,
        end_frame=None,
        description="Explosive burpee sequence (10.3s, dz=0.60m, high knee/hip peak torque)",
    ),
    ClipSpec(
        clip_id="lafan_sprint1_s4",
        suite="agile",
        filename="lafan1__sprint1_subject4__be991caa27cb__10277-12206__clean_11906_12206.npz",
        start_frame=0,
        end_frame=None,
        description="High-speed sprint (6.0s, rv_xy95=5.12 m/s, extreme stride frequency)",
    ),
)

# 3) Held-Out Generalization Suite (10 zero-overlap clips across 100style, LAFAN1, NAS MoCap; total ~143s)
HELD_OUT_CLIPS: tuple[ClipSpec, ...] = (
    ClipSpec(
        clip_id="ho_100s_aeroplane",
        suite="held_out",
        filename="100style__Aeroplane_FW__e38a7df01630__0-6558__clean_0_500.npz",
        description="100STYLE Aeroplane forward walk (10.0s)",
    ),
    ClipSpec(
        clip_id="ho_100s_balance",
        suite="held_out",
        filename="100style__Balance_FW__318c0c2a9df8__0-11394__clean_10800_11300.npz",
        description="100STYLE Balance beam walk (10.0s)",
    ),
    ClipSpec(
        clip_id="ho_100s_cat",
        suite="held_out",
        filename="100style__Cat_FW__3608fba097ab__0-6381__clean_0_750.npz",
        description="100STYLE Cat stylized low-crouch walk (15.0s)",
    ),
    ClipSpec(
        clip_id="ho_100s_highknees",
        suite="held_out",
        filename="100style__HighKnees_FW__c72e96b630f2__0-8619__clean_0_500.npz",
        description="100STYLE High-knees march (10.0s)",
    ),
    ClipSpec(
        clip_id="ho_100s_march",
        suite="held_out",
        filename="100style__March_FW__8ade908da083__0-6088__clean_450_950.npz",
        description="100STYLE March forward (10.0s)",
    ),
    ClipSpec(
        clip_id="ho_lafan_walk3_a",
        suite="held_out",
        filename="lafan1__walk3_subject1__7026c86af054__0-12332__clean_10950_11950.npz",
        description="LAFAN1 walk3 subject1 segment A (20.0s)",
    ),
    ClipSpec(
        clip_id="ho_lafan_walk3_b",
        suite="held_out",
        filename="lafan1__walk3_subject1__7026c86af054__0-12332__clean_8250_9250.npz",
        description="LAFAN1 walk3 subject1 segment B (20.0s)",
    ),
    ClipSpec(
        clip_id="ho_nas_turn_l_a003",
        suite="held_out",
        filename="nas_mocap__woman_turn_L_A_003_retargeted.npz",
        description="NAS MoCap left turn A003 (19.0s)",
    ),
    ClipSpec(
        clip_id="ho_nas_turn_r_a004",
        suite="held_out",
        filename="nas_mocap__woman_turn_R_A_004_retargeted.npz",
        description="NAS MoCap right turn A004 (18.3s)",
    ),
    ClipSpec(
        clip_id="ho_nas_turn_l_c002",
        suite="held_out",
        filename="nas_mocap__woman_turn_L_C_002_retargeted.npz",
        description="NAS MoCap left turn C002 (10.8s)",
    ),
)

SUITES: dict[str, tuple[ClipSpec, ...]] = {
    "hard_dance": HARD_DANCE_CLIPS,
    "hard_dance_full": HARD_DANCE_FULL_CLIPS,
    "agile": AGILE_CLIPS,
    "held_out": HELD_OUT_CLIPS,
    "core_10": HARD_DANCE_CLIPS + AGILE_CLIPS,
    "all_20": HARD_DANCE_CLIPS + AGILE_CLIPS + HELD_OUT_CLIPS,
}


def get_suite_clips(suite_name: str) -> list[ClipSpec]:
    if suite_name not in SUITES:
        raise ValueError(f"Unknown suite {suite_name!r}; expected one of {tuple(SUITES.keys())}")
    return list(SUITES[suite_name])


def load_clip_arrays(spec: ClipSpec, target_joint_names: Sequence[str] | None = None):
    """Read-only load of a ClipSpec into (root_p, root_q_wxyz, q_native, fps)."""
    d = np.load(spec.path, allow_pickle=False)
    if "base_pos_w" in d:
        root_p = d["base_pos_w"]
        root_q = d["base_quat_w"]
        fps = float(d["framerate"].reshape(-1)[0])
    else:
        root_p = d["body_pos_w"][:, 0]
        root_q = d["body_quat_w"][:, 0]
        fps = float(d["fps"].reshape(-1)[0])
    q = d["joint_pos"]
    if target_joint_names is not None and "joint_names" in d:
        names = tuple(str(x) for x in d["joint_names"].tolist())
        tgt = tuple(target_joint_names)
        if names != tgt:
            q = q[:, [names.index(n) for n in tgt]]
    s = spec.start_frame
    e = spec.end_frame if spec.end_frame is not None else q.shape[0]
    return root_p[s:e].copy(), root_q[s:e].copy(), q[s:e].copy(), fps


def build_sliced_motion_lib(specs: Sequence[ClipSpec], kin, device: str, end_hold_frames: int = 0):
    """Build a PartyMimic MotionLib directly from ClipSpecs (strictly read-only, no temp files)."""
    from partymimic.adam_v2.adam_v2_constants import JOINT_NAMES
    from partymimic.motion import MotionLib

    spec_by_key = {f"{i:04d}__{sp.clip_id}": sp for i, sp in enumerate(specs)}
    keys = list(spec_by_key.keys())

    def _loader(key: str):
        return load_clip_arrays(spec_by_key[key], target_joint_names=JOINT_NAMES)

    mlib = MotionLib(keys, kin, device, _loader, end_hold_frames=end_hold_frames)
    mlib.names = [sp.clip_id for sp in specs]
    return mlib


SlicedMotionLib = build_sliced_motion_lib
