"""Centralized external asset and output path configuration for URA.

All host-specific external paths default to the original ``s92`` workspace layout for
backward compatibility, and can be overridden cleanly via ``URA_*`` environment variables
(see ``.env.example``).

Run ``python3 -m ura.paths`` (or ``ura-paths`` after ``pip install -e .``) to inspect
resolved paths and check asset availability on the current machine.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

DEFAULT_DATA_ROOT = "/root/autodl-tmp/URA-repro-data"
DEFAULT_PARTYMIMIC_ROOT = "/root/PartyMimic"
DEFAULT_ADAM_CLIPS_ROOT = "/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips"
DEFAULT_G1_LAFAN34_NPZ = "/root/differential_policies/data/lafan34_g1_50hz.npz"
DEFAULT_MOTIFORGE_ASSETS = "/root/MotiForgeAssets"
DEFAULT_WMRL_ASSETS = "/root/wmrl_rua_ws/assets"
DEFAULT_UNITREE_G1_MJCF = (
    "/root/PartyMimic/.venv/lib/python3.13/site-packages/"
    "mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml"
)
_ADAM_V2_CKPT_REL = "logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt"
_ADAM_V2_MJCF_REL = "assets/adam_v2/adam2_0731.xml"


def _detect_mjlab_g1_mjcf() -> str | None:
    """Locate Unitree G1 MJCF inside an installed ``mjlab`` package if available."""
    try:
        spec = importlib.util.find_spec("mjlab")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for base in spec.submodule_search_locations:
        candidate = Path(base) / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
        if candidate.is_file():
            return str(candidate)
    return None


@dataclass(frozen=True)
class URAPaths:
    """Resolved external asset and default output paths."""

    data_root: Path
    partymimic_root: Path
    partymimic_src: Path
    adam_v2_ckpt: Path
    adam_v2_mjcf: Path
    unitree_g1_mjcf: Path
    adam_clips_root: Path
    g1_lafan34_npz: Path
    zoo_data_root: Path
    motiforge_assets: Path
    wmrl_assets: Path
    render_dir: Path

    @property
    def default_pretrain_dir(self) -> Path:
        return self.data_root / "checkpoints" / "wav_cross"

    @property
    def default_adapt_dir(self) -> Path:
        return self.data_root / "adapt_runs" / "default"

    @property
    def default_adapt_cli_dir(self) -> Path:
        return self.data_root / "adapt_runs" / "run"

    @property
    def default_baselines_dir(self) -> Path:
        return self.data_root / "baselines"

    def as_dict(self) -> dict[str, str]:
        return {
            "URA_DATA_ROOT": str(self.data_root),
            "URA_PARTYMIMIC_ROOT": str(self.partymimic_root),
            "URA_PARTYMIMIC_SRC": str(self.partymimic_src),
            "URA_ADAM_V2_CKPT": str(self.adam_v2_ckpt),
            "URA_ADAM_V2_MJCF": str(self.adam_v2_mjcf),
            "URA_UNITREE_G1_MJCF": str(self.unitree_g1_mjcf),
            "URA_ADAM_CLIPS_ROOT": str(self.adam_clips_root),
            "URA_G1_LAFAN34_NPZ": str(self.g1_lafan34_npz),
            "URA_ZOO_DATA_ROOT": str(self.zoo_data_root),
            "URA_MOTIFORGE_ASSETS": str(self.motiforge_assets),
            "URA_WMRL_ASSETS": str(self.wmrl_assets),
            "URA_RENDER_DIR": str(self.render_dir),
        }


def resolve_paths(env: Mapping[str, str] | None = None, *, detect_mjlab: bool = True) -> URAPaths:
    """Resolve all URA external paths from ``env`` (defaults to ``os.environ``)."""
    source = os.environ if env is None else env

    def _get(key: str, default: str) -> str:
        val = source.get(key)
        return val if val else default

    data_root = Path(_get("URA_DATA_ROOT", DEFAULT_DATA_ROOT))
    pm_root = Path(_get("URA_PARTYMIMIC_ROOT", DEFAULT_PARTYMIMIC_ROOT))
    pm_src = Path(_get("URA_PARTYMIMIC_SRC", str(pm_root / "src")))
    adam_ckpt = Path(_get("URA_ADAM_V2_CKPT", str(pm_root / _ADAM_V2_CKPT_REL)))
    adam_mjcf = Path(_get("URA_ADAM_V2_MJCF", str(pm_root / _ADAM_V2_MJCF_REL)))

    g1_override = source.get("URA_UNITREE_G1_MJCF")
    if g1_override:
        g1_mjcf = Path(g1_override)
    else:
        detected = _detect_mjlab_g1_mjcf() if detect_mjlab else None
        g1_mjcf = Path(detected or DEFAULT_UNITREE_G1_MJCF)

    return URAPaths(
        data_root=data_root,
        partymimic_root=pm_root,
        partymimic_src=pm_src,
        adam_v2_ckpt=adam_ckpt,
        adam_v2_mjcf=adam_mjcf,
        unitree_g1_mjcf=g1_mjcf,
        adam_clips_root=Path(_get("URA_ADAM_CLIPS_ROOT", DEFAULT_ADAM_CLIPS_ROOT)),
        g1_lafan34_npz=Path(_get("URA_G1_LAFAN34_NPZ", DEFAULT_G1_LAFAN34_NPZ)),
        zoo_data_root=Path(_get("URA_ZOO_DATA_ROOT", str(data_root / "robot_zoo"))),
        motiforge_assets=Path(_get("URA_MOTIFORGE_ASSETS", DEFAULT_MOTIFORGE_ASSETS)),
        wmrl_assets=Path(_get("URA_WMRL_ASSETS", DEFAULT_WMRL_ASSETS)),
        render_dir=Path(_get("URA_RENDER_DIR", str(data_root / "videos"))),
    )


def _safe_path_status(path: Path) -> tuple[bool, str]:
    """Check path availability without failing on unreadable parent directories (e.g. ``/root``)."""
    try:
        if path.is_dir():
            return True, "dir"
        if path.is_file():
            return True, "file"
        if path.exists():
            return True, "other"
        return False, "missing"
    except PermissionError:
        return False, "unreadable"
    except OSError:
        return False, "error"


def ensure_partymimic_on_path(env: Mapping[str, str] | None = None) -> str:
    """Prepend resolved PartyMimic ``src`` directory to ``sys.path`` if it exists."""
    src = str(resolve_paths(env, detect_mjlab=False).partymimic_src)
    exists, kind = _safe_path_status(Path(src))
    if exists and kind == "dir" and src not in sys.path:
        sys.path.insert(0, src)
    return src


def check_paths(env: Mapping[str, str] | None = None) -> dict[str, dict[str, object]]:
    """Return a structured availability report for every configured external path."""
    resolved = resolve_paths(env)
    report: dict[str, dict[str, object]] = {}
    for key, value in resolved.as_dict().items():
        exists, kind = _safe_path_status(Path(value))
        report[key] = {
            "path": value,
            "exists": exists,
            "kind": kind,
        }
    return report


PATHS = resolve_paths()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect resolved URA external asset paths.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any path is missing")
    args = parser.parse_args(argv)

    report = check_paths()
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        width = max(len(k) for k in report)
        for key, info in report.items():
            if info["exists"]:
                status = "OK     "
            elif info["kind"] == "unreadable":
                status = "NO_PERM"
            else:
                status = "MISSING"
            print(f"{key:<{width}}  [{status}]  {info['path']}")

    if args.strict and not all(info["exists"] for info in report.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
