"""Unit tests for centralized path resolution, packaging metadata, and CLI wiring."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

from ura.paths import (
    DEFAULT_ADAM_CLIPS_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_G1_LAFAN34_NPZ,
    DEFAULT_MOTIFORGE_ASSETS,
    DEFAULT_PARTYMIMIC_ROOT,
    DEFAULT_UNITREE_G1_MJCF,
    DEFAULT_WMRL_ASSETS,
    check_paths,
    ensure_partymimic_on_path,
    main as paths_main,
    resolve_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_default_paths_preserve_legacy_s92_defaults():
    paths = resolve_paths({}, detect_mjlab=False)
    assert str(paths.data_root) == DEFAULT_DATA_ROOT
    assert str(paths.partymimic_root) == DEFAULT_PARTYMIMIC_ROOT
    assert str(paths.partymimic_src) == "/root/PartyMimic/src"
    assert str(paths.adam_v2_ckpt) == (
        "/root/PartyMimic/logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/ckpt_250000.pt"
    )
    assert str(paths.adam_v2_mjcf) == "/root/PartyMimic/assets/adam_v2/adam2_0731.xml"
    assert str(paths.unitree_g1_mjcf) == DEFAULT_UNITREE_G1_MJCF
    assert str(paths.adam_clips_root) == DEFAULT_ADAM_CLIPS_ROOT
    assert str(paths.g1_lafan34_npz) == DEFAULT_G1_LAFAN34_NPZ
    assert str(paths.zoo_data_root) == "/root/autodl-tmp/URA-repro-data/robot_zoo"
    assert str(paths.motiforge_assets) == DEFAULT_MOTIFORGE_ASSETS
    assert str(paths.wmrl_assets) == DEFAULT_WMRL_ASSETS
    assert str(paths.render_dir) == "/root/autodl-tmp/URA-repro-data/videos"


def test_root_env_overrides_cascade_and_specific_overrides_win(tmp_path):
    data_root = tmp_path / "data"
    pm_root = tmp_path / "pm"
    custom_ckpt = tmp_path / "custom_ckpt.pt"
    custom_g1 = tmp_path / "g1.xml"

    paths = resolve_paths(
        {
            "URA_DATA_ROOT": str(data_root),
            "URA_PARTYMIMIC_ROOT": str(pm_root),
            "URA_ADAM_V2_CKPT": str(custom_ckpt),
            "URA_UNITREE_G1_MJCF": str(custom_g1),
        },
        detect_mjlab=False,
    )
    assert paths.data_root == data_root
    assert paths.zoo_data_root == data_root / "robot_zoo"
    assert paths.render_dir == data_root / "videos"
    assert paths.default_pretrain_dir == data_root / "checkpoints" / "wav_cross"
    assert paths.partymimic_src == pm_root / "src"
    assert paths.adam_v2_mjcf == pm_root / "assets" / "adam_v2" / "adam2_0731.xml"
    assert paths.adam_v2_ckpt == custom_ckpt
    assert paths.unitree_g1_mjcf == custom_g1


def test_ensure_partymimic_on_path_only_inserts_existing_dir_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    missing = tmp_path / "does_not_exist"
    returned_missing = ensure_partymimic_on_path({"URA_PARTYMIMIC_SRC": str(missing)})
    assert returned_missing == str(missing)
    assert str(missing) not in sys.path

    existing = tmp_path / "pm_src"
    existing.mkdir()
    ensure_partymimic_on_path({"URA_PARTYMIMIC_SRC": str(existing)})
    ensure_partymimic_on_path({"URA_PARTYMIMIC_SRC": str(existing)})
    assert sys.path.count(str(existing)) == 1
    assert sys.path[0] == str(existing)


def test_check_paths_and_cli_json_and_strict(tmp_path, capsys, monkeypatch):
    existing_dir = tmp_path / "data"
    existing_dir.mkdir()
    existing_file = tmp_path / "lafan.npz"
    existing_file.write_bytes(b"ok")

    env = {
        "URA_DATA_ROOT": str(existing_dir),
        "URA_G1_LAFAN34_NPZ": str(existing_file),
        "URA_PARTYMIMIC_ROOT": str(tmp_path / "missing_pm"),
    }
    report = check_paths(env)
    assert report["URA_DATA_ROOT"]["exists"] is True
    assert report["URA_DATA_ROOT"]["kind"] == "dir"
    assert report["URA_G1_LAFAN34_NPZ"]["exists"] is True
    assert report["URA_G1_LAFAN34_NPZ"]["kind"] == "file"
    assert report["URA_PARTYMIMIC_ROOT"]["exists"] is False
    assert report["URA_PARTYMIMIC_ROOT"]["kind"] == "missing"

    for key, val in env.items():
        monkeypatch.setenv(key, val)
    assert paths_main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["URA_DATA_ROOT"]["path"] == str(existing_dir)
    assert paths_main(["--strict"]) == 1


def test_python_module_cli_invocation():
    proc = subprocess.run(
        [sys.executable, "-m", "ura.paths", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert "URA_DATA_ROOT" in data
    assert "URA_PARTYMIMIC_ROOT" in data


def test_pyproject_metadata_and_script_targets_exist():
    meta = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = meta["project"]
    assert project["name"] == "ura-humanoid"
    scripts = project["scripts"]
    assert "ura-paths" in scripts and "ura-adapt" in scripts and "ura-train" in scripts
    for target in scripts.values():
        module_name, func_name = target.split(":")
        rel_path = Path(*module_name.split(".")).with_suffix(".py")
        full_path = REPO_ROOT / rel_path
        assert full_path.is_file(), f"Missing entry-point file: {full_path}"
        assert f"def {func_name}(" in full_path.read_text(encoding="utf-8")
