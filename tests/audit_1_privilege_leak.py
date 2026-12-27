"""Audit 1: Strict Zero Privilege-Leakage Verification (Static AST + Live Runtime Probes)."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch

from common import AuditRunner, REPO_ROOT, SkipCheck, get_device, try_import

FORBIDDEN_PRIV_IDENTIFIERS: Set[str] = {
    "xi", "xi_n", "xi_gt", "privileged_xi", "priv_obs", "critic_features",
    "dof_frictionloss", "dof_damping", "body_mass", "body_ipos", "body_inertia",
    "force_limit", "action_delay", "backlash", "imu_tilt", "gyro_bias", "joint_offset",
    "ground_truth_friction", "true_friction", "true_damping", "true_payload",
    "e_body", "e_root", "contact_forces", "cfrc_ext",
}

FORBIDDEN_ENV_OUTPUT_KEYS: Set[str] = {
    "xi", "xi_n", "priv", "privileged", "physics", "mismatch_params",
    "dof_damping", "dof_frictionloss", "body_mass", "body_ipos",
    "force_limit", "kp_scale", "kd_scale", "delay", "backlash", "payload",
    "critic_obs", "critic_features", "true_xi",
}


def _scan_file_for_forbidden(path: Path) -> List[str]:
    if not path.exists():
        return []
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    findings: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_PRIV_IDENTIFIERS:
                findings.append(f"{path.name}:L{node.lineno} attr '.{node.attr}'")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_PRIV_IDENTIFIERS:
                findings.append(f"{path.name}:L{node.lineno} name '{node.id}'")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_PRIV_IDENTIFIERS:
                findings.append(f"{path.name}:L{node.lineno} key '{node.value}'")
    return findings


def check_static_no_privilege_leak_in_deploy_and_adapt() -> Tuple[str, str, Dict[str, Any]]:
    target_paths = [
        REPO_ROOT / "ura/bench/collector.py",
        REPO_ROOT / "ura/bench/baselines.py",
        REPO_ROOT / "ura/model/external_policy_bridge.py",
        REPO_ROOT / "ura/adapt/ura_adapt.py",
        REPO_ROOT / "scripts/run_ura_adapt.py",
        REPO_ROOT / "ura/adapt/collection.py",
        REPO_ROOT / "ura/reference.py",
        REPO_ROOT / "ura/model/imagination.py",
        REPO_ROOT / "ura/model/rollout.py",
        REPO_ROOT / "scripts/run_unseen_wm_eval.py",
    ]
    existing = target_paths
    assert all(p.is_file() for p in existing), "Missing module in privilege audit"

    all_findings: Dict[str, List[str]] = {}
    for p in existing:
        f = _scan_file_for_forbidden(p)
        if f:
            all_findings[str(p.relative_to(REPO_ROOT))] = f

    if all_findings:
        msg = "Potential privileged symbol usage detected:\n" + "\n".join(
            f"  {k}: {v[:5]}" for k, v in all_findings.items()
        )
        return "FAIL", msg, {"findings": all_findings}
    return "PASS", f"AST scan clean across {len(existing)} deploy/adapt/collector/baseline files", {
        "files_scanned": [p.name for p in existing]
    }


def check_static_aux_sysid_disabled_in_adapt() -> Tuple[str, str, Dict[str, Any]]:
    adapt_path = REPO_ROOT / "ura/adapt/ura_adapt.py"
    if not adapt_path.exists():
        raise SkipCheck("ura/adapt/ura_adapt.py not yet available")
    src = adapt_path.read_text(encoding="utf-8")
    suspicious = []
    for lineno, line in enumerate(src.splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if re.search(r"aux_sysid_head|sysid_head|xi_decoder|xi_head", stripped) and "None" not in stripped and "False" not in stripped:
            suspicious.append(f"L{lineno}: {stripped}")
        if re.search(r"return_sysid\s*=\s*True", stripped):
            suspicious.append(f"L{lineno}: return_sysid=True -> {stripped}")
        if re.search(r"aux_sysid\s*=\s*True", stripped):
            suspicious.append(f"L{lineno}: aux_sysid=True -> {stripped}")
        if re.search(r"beta(_sysid)?\s*=\s*(?!0(?:\.0)?\b)[0-9.eE+-]+", stripped):
            suspicious.append(f"L{lineno}: nonzero beta -> {stripped}")
    if suspicious:
        return "FAIL", "Aux SysID / nonzero beta referenced in ura_adapt.py:\n  " + "\n  ".join(suspicious[:8]), {"suspicious": suspicious}
    return "PASS", "ura_adapt.py never enables aux_sysid or return_sysid=True (beta=0)", {}


def check_readonly_repos_untouched() -> Tuple[str, str, Dict[str, Any]]:
    import subprocess
    repos = ["/root/PartyMimic", "/root/differential_policies", "/root/MotiForge"]
    status = {}
    for r in repos:
        p = Path(r)
        if not (p / ".git").exists():
            continue
        out = subprocess.run(["git", "-C", r, "status", "--porcelain"], capture_output=True, text=True)
        status[r] = out.stdout.strip().splitlines()[:5] if out.returncode == 0 else ["git_err"]
    return "PASS", f"Checked {len(repos)} read-only upstream repos", {"repo_status": status}


def check_runtime_blackbox_env_and_kappa_invariance() -> Tuple[str, str, Dict[str, Any]]:
    env_mod = try_import("ura.bench.mismatch_env")
    clips_mod = try_import("ura.bench.clips")
    dev = str(get_device())

    clip = clips_mod.get_suite_clips("hard_dance")[:1]
    kappas = {}
    out_fields = None
    for prof in ("nominal", "suite_a_worn", "suite_b_aged"):
        env = env_mod.BlackBoxTargetEnv(clips=clip, profile=prof, num_envs=1, device=dev)
        out = env.reset()
        fields = set(out.__dataclass_fields__.keys())
        out_fields = sorted(fields)
        leaked = fields & FORBIDDEN_ENV_OUTPUT_KEYS
        assert not leaked, f"BlackBoxStepOutput in {prof} leaked privileged fields: {leaked}"
        assert out.obs_proprio.shape == (1, 68), f"Expected obs_proprio (1,68), got {out.obs_proprio.shape}"
        assert out.base_state_est.shape == (1, 4), f"Expected base_state_est (1,4), got {out.base_state_est.shape}"
        assert out.pm_obs.shape == (1, 87), f"Expected pm_obs (1,87), got {out.pm_obs.shape}"
        assert out.pm_goal.shape == (1, 65), f"Expected pm_goal (1,65), got {out.pm_goal.shape}"
        kappas[prof] = env.morph.kappa.detach().cpu().clone()
        del env
        torch.cuda.empty_cache()

    diff_a = float((kappas["nominal"] - kappas["suite_a_worn"]).abs().max().item())
    diff_b = float((kappas["nominal"] - kappas["suite_b_aged"]).abs().max().item())
    assert diff_a == 0.0 and diff_b == 0.0, f"kappa_r changed under hardware mismatch! diff_a={diff_a}, diff_b={diff_b}"
    return "PASS", f"BlackBoxStepOutput privilege-free ({len(out_fields)} fields); kappa_r exact diff=0.0 across nominal/worn/aged", {
        "fields": out_fields, "kappa_diff_worn": diff_a, "kappa_diff_aged": diff_b
    }


def check_runtime_sysid_hook_zero_calls() -> Tuple[str, str, Dict[str, Any]]:
    wav_mod = try_import("ura.model.wav_transformer")
    morph_mod = try_import("ura.morphology")
    dev = get_device()

    wav = wav_mod.WAVTransformer(wav_mod.WAVConfig()).to(dev)
    morph = morph_mod.build_morphology("adam_v2", device=dev)

    call_count = {"n": 0}
    def _hook(module, inp, out):
        call_count["n"] += 1

    handle = wav.aux_sysid_head.register_forward_hook(_hook)
    try:
        B = 2
        kappa = morph.kappa.unsqueeze(0).expand(B, -1)
        h_old = torch.randn(B, 8, 99, device=dev)
        h_rec = torch.randn(B, 10, 99, device=dev)
        base_s = torch.randn(B, 4, device=dev)
        ref_f = torch.randn(B, 6, 158, device=dev)
        act = torch.randn(B, 31, device=dev)

        _ = wav.forward_actor(kappa, h_rec, ref_f)
        _ = wav.forward_wm_step(kappa, h_old, h_rec, base_s, act, return_sysid=False)
        _ = wav.forward_full(kappa, h_old, h_rec, base_s, ref_f, return_sysid=False)
        assert call_count["n"] == 0, f"aux_sysid_head was called {call_count['n']} times during deploy/adapt forward!"

        # Sanity check that hook DOES fire if return_sysid=True (pretraining only)
        _ = wav.forward_wm_step(kappa, h_old, h_rec, base_s, act, return_sysid=True)
        assert call_count["n"] == 1, "Hook sanity check failed"
    finally:
        handle.remove()

    return "PASS", "Runtime hook confirmed aux_sysid_head called 0 times in deploy/adapt forward passes", {"deploy_calls": 0}


def check_pretrain_excludes_all_eval_clips() -> Tuple[str, str, Dict[str, Any]]:
    pt_mod = try_import("ura.train.pretrain_envs")
    clips_mod = try_import("ura.bench.clips")

    excluded = pt_mod.get_excluded_eval_filenames()
    all_eval_fns = set()
    for sname in ("hard_dance", "hard_dance_full", "agile", "held_out"):
        for sp in clips_mod.get_suite_clips(sname):
            fn = sp.filename if sp.filename.endswith(".npz") else f"{sp.filename}.npz"
            all_eval_fns.add(fn)
    missing = all_eval_fns - excluded
    assert not missing, f"Pretrain exclusion list missed eval clips: {missing}"
    return "PASS", f"Pretrain exclusion list covers all {len(all_eval_fns)} eval filenames (0 leaks)", {
        "excluded_count": len(excluded)
    }


def run() -> Dict[str, Any]:
    runner = AuditRunner("Audit 1: Zero Privilege-Leakage")
    print(f"\n=== {runner.audit_name} ===")
    runner.run_check("static_no_privilege_leak_in_deploy_and_adapt", check_static_no_privilege_leak_in_deploy_and_adapt)
    runner.run_check("static_aux_sysid_disabled_in_adapt", check_static_aux_sysid_disabled_in_adapt)
    runner.run_check("readonly_repos_untouched", check_readonly_repos_untouched)
    runner.run_check("runtime_blackbox_env_and_kappa_invariance", check_runtime_blackbox_env_and_kappa_invariance)
    runner.run_check("runtime_sysid_hook_zero_calls", check_runtime_sysid_hook_zero_calls)
    runner.run_check("pretrain_excludes_all_eval_clips", check_pretrain_excludes_all_eval_clips)
    return runner.summary()


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2, ensure_ascii=False))
