"""Shared utilities, constants, and independent ground-truth references for URA audits."""
from __future__ import annotations

import os
import sys
import math
import json
import time
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Enforce GPU 4 isolation for verifier unless explicitly overridden for CPU-only tests
if os.environ.get("VERIFIER_ALLOW_CPU_ONLY", "0") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "4"

REPO_ROOT = Path("/root/URA-repro")
DATA_ROOT = Path("/root/autodl-tmp/URA-repro-data")
PARTYMIMIC_ROOT = Path("/root/PartyMimic")
PARTYMIMIC_SRC = PARTYMIMIC_ROOT / "src"
ADAM_V2_XML = PARTYMIMIC_ROOT / "assets/adam_v2/adam2_0731.xml"
ADAM_V2_CKPT = PARTYMIMIC_ROOT / "logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt"
CLIPS_DIR = Path("/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips")

for p in (str(REPO_ROOT), str(PARTYMIMIC_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Canonical 31-slot joint specification (SPEC.md §3.1 & Contract V1)
CANONICAL_SLOTS: List[str] = [
    # 0..5 Left Leg
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    # 6..11 Right Leg
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    # 12..14 Waist (Yaw, Roll, Pitch!)
    "waist_yaw", "waist_roll", "waist_pitch",
    # 15..16 Head
    "head_yaw", "head_pitch",
    # 17..23 Left Arm
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    # 24..30 Right Arm
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
    "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
]
assert len(CANONICAL_SLOTS) == 31

# Exact Adam V2 25-DoF joint order in PartyMimic (ENV_AUDIT.md §2.2)
ADAM_V2_JOINTS: List[str] = [
    "hipPitch_Left", "hipRoll_Left", "hipYaw_Left", "kneePitch_Left", "anklePitch_Left", "ankleRoll_Left",
    "hipPitch_Right", "hipRoll_Right", "hipYaw_Right", "kneePitch_Right", "anklePitch_Right", "ankleRoll_Right",
    "waistRoll", "waistPitch", "waistYaw",
    "shoulderPitch_Left", "shoulderRoll_Left", "shoulderYaw_Left", "elbow_Left", "wristYaw_Left",
    "shoulderPitch_Right", "shoulderRoll_Right", "shoulderYaw_Right", "elbow_Right", "wristYaw_Right",
]

# Expected Adam V2 index (0..24) -> canonical 31-slot index (0..30)
# Crucially: Adam V2 idx 12 (waistRoll) -> slot 13; idx 13 (waistPitch) -> slot 14; idx 14 (waistYaw) -> slot 12!
ADAM_V2_TO_SLOT_IDX: List[int] = [
    0, 1, 2, 3, 4, 5,       # L leg
    6, 7, 8, 9, 10, 11,     # R leg
    13, 14, 12,             # Waist: Roll->13, Pitch->14, Yaw->12
    17, 18, 19, 20, 23,     # L arm (wrist_roll=21, wrist_pitch=22 absent; wrist_yaw=23)
    24, 25, 26, 27, 30,     # R arm (wrist_roll=28, wrist_pitch=29 absent; wrist_yaw=30)
]
ADAM_V2_ABSENT_SLOTS = {15, 16, 21, 22, 28, 29}

ADAM_V2_TRACKED_BODIES: List[str] = [
    "base_link",
    "waistYaw_link",
    "shoulderRoll_left_link",
    "shoulderRoll_right_link",
    "elbow_left_link",
    "elbow_right_link",
    "wristYaw_left_link",
    "wristYaw_right_link",
    "hipRoll_left_link",
    "hipRoll_right_link",
    "knee_left_link",
    "knee_right_link",
    "ankleRoll_left_link",
    "ankleRoll_right_link",
]

# 7x7 Block Attention Mask Ground Truth (SPEC.md §3.2)
# Order: 0:M, 1:H_old, 2:H_recent, 3:S, 4:R, 5:Q_a, 6:Q_s
BLOCK_NAMES = ["M", "H_old", "H_recent", "S", "R", "Q_a", "Q_s"]
EXPECTED_BLOCK_MASK = [
    # M  Ho Hr S  R  Qa Qs
    [1, 0, 0, 0, 0, 0, 0],  # M
    [1, 1, 1, 0, 0, 0, 0],  # H_old
    [1, 0, 1, 0, 0, 0, 0],  # H_recent
    [1, 1, 1, 1, 0, 0, 0],  # S
    [0, 0, 1, 0, 1, 0, 0],  # R
    [0, 0, 1, 0, 1, 1, 0],  # Q_a
    [1, 1, 1, 1, 0, 0, 1],  # Q_s
]

MAX_4MIN_STEPS = 12000  # 4 min * 60 s * 50 Hz


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS", "FAIL", "SKIP"
    detail: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


class AuditRunner:
    def __init__(self, audit_name: str):
        self.audit_name = audit_name
        self.results: List[CheckResult] = []

    def run_check(self, name: str, fn: Callable[[], Tuple[str, str, Dict[str, Any]]]) -> CheckResult:
        t0 = time.perf_counter()
        try:
            status, detail, metrics = fn()
        except SkipCheck as e:
            status, detail, metrics = "SKIP", str(e), {}
        except AssertionError as e:
            status, detail, metrics = "FAIL", f"AssertionError: {e}", {}
        except Exception as e:
            import traceback
            status, detail, metrics = "FAIL", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}", {}
        dt = time.perf_counter() - t0
        res = CheckResult(name=name, status=status, detail=detail, metrics=metrics, elapsed_s=round(dt, 3))
        self.results.append(res)
        tag = {"PASS": "[PASS]", "FAIL": "[FAIL]", "SKIP": "[SKIP]"}[status]
        print(f"  {tag} {name} ({dt:.2f}s): {detail.splitlines()[0] if detail else ""}")
        if status == "FAIL" and "\n" in detail:
            for line in detail.splitlines()[1:]:
                print(f"         {line}")
        return res

    def summary(self) -> Dict[str, Any]:
        counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
        for r in self.results:
            counts[r.status] = counts.get(r.status, 0) + 1
        return {
            "audit": self.audit_name,
            "counts": counts,
            "checks": [
                {
                    "name": r.name,
                    "status": r.status,
                    "detail": r.detail,
                    "metrics": r.metrics,
                    "elapsed_s": r.elapsed_s,
                }
                for r in self.results
            ],
        }


class SkipCheck(Exception):
    pass


def try_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        raise SkipCheck(f"Module {module_name} not yet available ({e})")


def get_device():
    import torch
    if os.environ.get("VERIFIER_ALLOW_CPU_ONLY", "0") == "1":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda:0")  # Mapped to physical GPU 4 via CUDA_VISIBLE_DEVICES=4
    return torch.device("cpu")
