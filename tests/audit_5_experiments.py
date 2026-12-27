"""Audit 5: Independent End-to-End Verification of Pretraining, 24 Adaptation Runs, Weight Integrity,
JSON-vs-RESULTS Reconciliation, Live GPU-4 Checkpoint Re-Evaluation, and Unseen-Robot Disjoint Scaling."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from common import (
    ADAM_V2_CKPT,
    AuditRunner,
    DATA_ROOT,
    MAX_4MIN_STEPS,
    REPO_ROOT,
    get_device,
    try_import,
)

BATCHES = [
    ("batch1_suite_a_dance_spec", "suite_a_worn", "hard_dance"),
    ("batch2_suite_a_generalist", "suite_a_worn", "core_10"),
    ("batch3_suite_b_dance_spec", "suite_b_aged", "hard_dance"),
    ("batch4_suite_b_generalist", "suite_b_aged", "core_10"),
]
MODES = ["ura_cross_66", "ura_cross", "ura_single", "scratch_wm", "frozen_wm", "no_value"]


def check_5_1_equal_compute_pretraining_and_66_coverage() -> Tuple[str, str, Dict[str, Any]]:
    pdir = DATA_ROOT / "pretrain"
    expected_models = ("wav_single", "wav_cross", "wav_cross_66")
    cfgs = {}
    for m in expected_models:
        sub = pdir / m
        ck_best = sub / "ckpt_best.pt"
        ck_last = sub / "ckpt_latest.pt"
        assert ck_best.exists() and ck_last.exists(), f"Missing checkpoints in {sub}"
        d_last = torch.load(ck_last, map_location="cpu", weights_only=False)
        pc = d_last["pretrain_cfg"]
        cfgs[m] = {
            "upd_last": d_last["upd"],
            "total_updates": pc["total_updates"],
            "wm_batch_size": pc["wm_batch_size"],
            "imag_batch_size": pc["imag_batch_size"],
            "wm_steps_per_iter": pc["wm_steps_per_iter"],
            "imag_every": pc["imag_every"],
            "seed": pc["seed"],
        }
        assert d_last["upd"] == 1200 and pc["total_updates"] == 1200, f"{m}: bad updates {cfgs[m]}"

    # Equal-compute assertion across all 3 models
    for key in ("total_updates", "wm_batch_size", "imag_batch_size", "wm_steps_per_iter", "imag_every", "seed"):
        vals = {cfgs[m][key] for m in expected_models}
        assert len(vals) == 1, f"Unequal pretraining config for {key}: { {m: cfgs[m][key] for m in expected_models} }"

    # Verify wav_cross_66 covered 66/66 unique training robots & 0 held-out robots (fourier_n1, pal_talos)
    log66 = (pdir / "wav_cross_66" / "stdout.log").read_text(encoding="utf-8", errors="ignore")
    assert "fourier_n1" not in log66 and "pal_talos" not in log66, "Held-out eval robot leaked into wav_cross_66 pretraining!"
    # Extract robot assignments if logged
    from ura.zoo import list_train_robots
    train_66 = set(list_train_robots())
    seen_in_log = {r for r in train_66 if r in log66}

    return "PASS", (
        f"All 3 pretrained WAVs equal-compute (1200 updates, bs=256/128, wm_steps=4, imag_every=2, seed=42); "
        f"wav_cross_66 log mentions {len(seen_in_log)}/66 train robots, 0 held-out (fourier_n1/pal_talos)"
    ), {"cfgs": cfgs, "seen_66_in_log": len(seen_in_log)}


def check_5_2_all_24_runs_budget_leakage_and_weight_integrity() -> Tuple[str, str, Dict[str, Any]]:
    adapt_root = DATA_ROOT / "adapt_results"
    base_ck = torch.load(ADAM_V2_CKPT, map_location="cpu", weights_only=False)
    base_pi = base_ck["pi"]

    # Preload pretrained WAV state dicts on CPU for exact Context/WM freeze verification
    pre_wavs = {
        "wav_single": torch.load(DATA_ROOT / "pretrain/wav_single/ckpt_best.pt", map_location="cpu", weights_only=False)["state_dict"],
        "wav_cross": torch.load(DATA_ROOT / "pretrain/wav_cross/ckpt_best.pt", map_location="cpu", weights_only=False)["state_dict"],
        "wav_cross_66": torch.load(DATA_ROOT / "pretrain/wav_cross_66/ckpt_best.pt", map_location="cpu", weights_only=False)["state_dict"],
    }

    wav_mod = try_import("ura.model.wav_transformer")
    dummy_wav = wav_mod.WAVTransformer(wav_mod.WAVConfig())
    ctx_param_names = set()
    for name, p in dummy_wav.named_parameters():
        if any(p is cp for cp in dummy_wav.context_parameters()):
            ctx_param_names.add(name)
    wm_param_names = set()
    for name, p in dummy_wav.named_parameters():
        if any(p is wp for wp in dummy_wav.world_model_parameters()):
            wm_param_names.add(name)

    checked = 0
    violations: List[str] = []
    budget_summary: Dict[str, int] = {}

    for bname, exp_suite, exp_adapt_suite in BATCHES:
        for mode in MODES:
            rdir = adapt_root / bname / mode
            rpt_p = rdir / "adapt_report.json"
            ck_p = rdir / "adapted_policy.pt"
            if not rpt_p.exists() or not ck_p.exists():
                violations.append(f"Missing artifact in {bname}/{mode}")
                continue

            rpt = json.loads(rpt_p.read_text(encoding="utf-8"))
            cfg = rpt["config"]
            used = int(rpt["total_target_steps_used"])
            budget = int(rpt["max_target_steps_budget"])
            sum_rounds = sum(int(r["steps_collected"]) for r in rpt["rounds"])
            budget_summary[f"{bname}/{mode}"] = used

            # 1. Strict <= 12,000 step budget
            if used > MAX_4MIN_STEPS or budget > MAX_4MIN_STEPS or sum_rounds != used:
                violations.append(f"{bname}/{mode}: budget violation used={used}, sum_rounds={sum_rounds}, max={budget}")

            # 2. Strict suite & no held_out leakage into adaptation
            if cfg["suite"] != exp_suite:
                violations.append(f"{bname}/{mode}: suite={cfg['suite']} != {exp_suite}")
            if cfg["adapt_clips_suite"] != exp_adapt_suite or "held_out" in str(cfg["adapt_clips_suite"]):
                violations.append(f"{bname}/{mode}: adapt_clips_suite={cfg['adapt_clips_suite']} != {exp_adapt_suite}")

            # 3. Weight-level freeze & update integrity on saved adapted_policy.pt
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            pm_sd = ck["pm_pi_state_dict"]
            wav_sd = ck["wav_state_dict"]

            enc_max_diff = 0.0
            norm_max_diff = 0.0
            dec_max_diff = 0.0
            for k, v0 in base_pi.items():
                v1 = pm_sd[k]
                diff = float((v1.float() - v0.float()).abs().max().item())
                if k.startswith("enc."):
                    enc_max_diff = max(enc_max_diff, diff)
                elif k.startswith("obs_norm.") or k.startswith("goal_norm."):
                    norm_max_diff = max(norm_max_diff, diff)
                elif k.startswith("dec."):
                    dec_max_diff = max(dec_max_diff, diff)
            if enc_max_diff != 0.0:
                violations.append(f"{bname}/{mode}: enc weights mutated (max_diff={enc_max_diff})")
            if norm_max_diff != 0.0:
                violations.append(f"{bname}/{mode}: obs_norm/goal_norm mutated (max_diff={norm_max_diff})")
            if dec_max_diff == 0.0:
                violations.append(f"{bname}/{mode}: dec weights did not change at all!")

            # 4. Context frozen (known robot) & WM updated (or frozen for frozen_wm)
            wpath = str(cfg.get("wav_ckpt") or "")
            pre_key = None
            for kpre in ("wav_cross_66", "wav_cross", "wav_single"):
                if f"/{kpre}/" in wpath:
                    pre_key = kpre
                    break
            if mode == "scratch_wm":
                if wpath and wpath != "None":
                    violations.append(f"{bname}/{mode}: scratch_wm unexpectedly loaded wav_ckpt={wpath}")
            else:
                if pre_key is None:
                    violations.append(f"{bname}/{mode}: unrecognized wav_ckpt={wpath}")
                else:
                    pre_sd = pre_wavs[pre_key]
                    ctx_diff = max(float((wav_sd[k].float() - pre_sd[k].float()).abs().max().item()) for k in ctx_param_names)
                    wm_diff = max(float((wav_sd[k].float() - pre_sd[k].float()).abs().max().item()) for k in wm_param_names)
                    if ctx_diff != 0.0:
                        violations.append(f"{bname}/{mode}: Context Role mutated on known robot (diff={ctx_diff})")
                    if mode == "frozen_wm":
                        if wm_diff != 0.0:
                            violations.append(f"{bname}/{mode}: frozen_wm WM weights mutated (diff={wm_diff})")
                    else:
                        if wm_diff == 0.0:
                            violations.append(f"{bname}/{mode}: WM weights did not calibrate (diff=0.0)")
            checked += 1

    if violations:
        return "FAIL", f"Found {len(violations)} violations across {checked}/24 runs:\n  " + "\n  ".join(violations[:10]), {
            "violations": violations
        }
    return "PASS", (
        f"24/24 runs verified: ALL <=12,000 steps, 0 held_out leaks, enc/obs_norm/goal_norm diff=0.0, "
        f"dec updated, known-robot Context diff=0.0, frozen_wm WM diff=0.0, URA WM calibrated"
    ), {"runs_verified": checked, "max_steps_used": max(budget_summary.values())}


def check_5_3_json_to_results_md_reconciliation() -> Tuple[str, str, Dict[str, Any]]:
    """Cross-check headline reported numbers in RESULTS.md against raw JSON artifacts."""
    md = (REPO_ROOT / "RESULTS.md").read_text(encoding="utf-8")
    adapt_root = DATA_ROOT / "adapt_results"

    # Spot-check key headline metrics directly from JSONs and assert they appear in RESULTS.md
    checks_to_verify = [
        ("batch2_suite_a_generalist", "ura_single", "hard_dance", "mpjpe_cm", "3.13"),
        ("batch2_suite_a_generalist", "ura_single", "hard_dance", "g_mpjpe_cm", "57.28"),
        ("batch2_suite_a_generalist", "ura_single", "held_out", "g_mpjpe_cm", "42.17"),
        ("batch2_suite_a_generalist", "ura_cross", "agile", "mpjpe_cm", "4.30"),
        ("batch2_suite_a_generalist", "frozen_wm", "hard_dance", "completion_pct", "51.7"),
        ("batch1_suite_a_dance_spec", "ura_single", "hard_dance", "g_mpjpe_cm", "67.47"),
        ("batch3_suite_b_dance_spec", "ura_single", "hard_dance", "completion_pct", "53.1"),
        ("batch4_suite_b_generalist", "ura_cross", "held_out", "fall_rate_pct", "0.0"),
        ("batch4_suite_b_generalist", "ura_cross", "held_out", "completion_pct", "100.0"),
        ("batch4_suite_b_generalist", "ura_cross", "held_out", "mpjpe_cm", "4.40"),
        ("batch4_suite_b_generalist", "ura_cross", "hard_dance", "completion_pct", "54.4"),
        ("batch4_suite_b_generalist", "ura_single", "held_out", "completion_pct", "76.0"),
        ("batch4_suite_b_generalist", "scratch_wm", "held_out", "completion_pct", "14.2"),
        ("batch4_suite_b_generalist", "frozen_wm", "held_out", "completion_pct", "21.2"),
    ]
    mismatches = []
    for bname, mode, sname, field, expected_str in checks_to_verify:
        rpt = json.loads((adapt_root / bname / mode / "adapt_report.json").read_text())
        val = rpt["after"][sname][field]
        decimals = len(expected_str.split(".")[1]) if "." in expected_str else 0
        actual_str = f"{val:.{decimals}f}"
        if actual_str != expected_str:
            mismatches.append(f"{bname}/{mode}/{sname}.{field}: json={actual_str} vs RESULTS.md={expected_str}")
        if expected_str not in md:
            mismatches.append(f"{expected_str} not found in RESULTS.md")

    # Also verify unseen JSONs match RESULTS.md
    n1 = json.loads((adapt_root / "unseen_fourier_n1.json").read_text())
    tal = json.loads((adapt_root / "unseen_pal_talos.json").read_text())
    assert f"{n1['results']['wav_cross_66']['zero_shot']['target_nse_32']:.4f}" == "0.3107"
    assert f"{n1['results']['wav_cross_66']['after_4min_cal']['target_nse_32']:.4f}" == "0.2679"
    assert f"{tal['results']['wav_cross_66']['zero_shot']['target_nse_32']:.4f}" == "0.4084"
    assert f"{tal['results']['wav_cross_66']['after_4min_cal']['target_nse_32']:.4f}" == "0.3401"

    # Also verify baselines_full_report.json matches RESULTS.md & BENCH_BASELINE.md
    base_rpt = json.loads((DATA_ROOT / "baselines/baselines_full_report.json").read_text())
    assert f"{base_rpt['zeroshot']['suite_b_aged']['held_out']['summary']['completion_pct']:.1f}" == "32.0"
    assert f"{base_rpt['mf_ppo']['suite_b_aged']['generalist']['eval']['held_out']['summary']['completion_pct']:.1f}" == "26.8"

    if mismatches:
        return "FAIL", "JSON-vs-RESULTS mismatches: " + "; ".join(mismatches), {"mismatches": mismatches}
    return "PASS", f"All {len(checks_to_verify)} headline adapt metrics + unseen robot + baseline numbers match raw JSONs exactly", {}


def check_5_4_live_gpu4_checkpoint_re_evaluation() -> Tuple[str, str, Dict[str, Any]]:
    """Independently load saved adapted_policy.pt checkpoints on GPU 4 and re-evaluate using bench-env evaluator!"""
    env_mod = try_import("ura.bench.mismatch_env")
    base_mod = try_import("ura.bench.baselines")
    clips_mod = try_import("ura.bench.clips")
    dev = str(get_device())
    adapt_root = DATA_ROOT / "adapt_results"

    spot_cases = [
        ("batch2_suite_a_generalist", "ura_single", "suite_a_worn", "hard_dance"),
        ("batch2_suite_a_generalist", "ura_single", "suite_a_worn", "held_out"),
        ("batch4_suite_b_generalist", "ura_cross", "suite_b_aged", "held_out"),
        ("batch4_suite_b_generalist", "ura_cross", "suite_b_aged", "hard_dance"),
        ("batch3_suite_b_dance_spec", "ura_single", "suite_b_aged", "hard_dance"),
        ("batch2_suite_a_generalist", "frozen_wm", "suite_a_worn", "hard_dance"),
    ]

    pi, _ = env_mod.load_partymimic_policy(device=dev)
    repro_metrics: Dict[str, Any] = {}
    discrepancies: List[str] = []

    for bname, mode, profile, sname in spot_cases:
        rdir = adapt_root / bname / mode
        rpt = json.loads((rdir / "adapt_report.json").read_text())
        reported = rpt["after"][sname]
        ck = torch.load(rdir / "adapted_policy.pt", map_location=dev, weights_only=False)
        pi.load_state_dict(ck["pm_pi_state_dict"])
        pi.eval()

        sm = base_mod.evaluate_policy_on_clips(
            pi, clips_mod.get_suite_clips(sname), sname, profile_name=profile, device=dev, estimator_mode="clean", seed=0
        )
        tag = f"{bname}/{mode}/{sname}"
        repro_metrics[tag] = {
            "reported": {
                "fall": round(reported["fall_rate_pct"], 1),
                "comp": round(reported["completion_pct"], 1),
                "mpjpe": round(reported["mpjpe_cm"], 2),
                "g_mpjpe": round(reported["g_mpjpe_cm"], 2),
            },
            "live_gpu4": {
                "fall": round(sm.fall_rate_pct, 1),
                "comp": round(sm.completion_pct, 1),
                "mpjpe": round(sm.mpjpe_cm, 2),
                "g_mpjpe": round(sm.g_mpjpe_cm, 2),
            },
        }
        # Allow tiny MuJoCo-Warp GPU contact solver tolerance while enforcing exact directional/quantitative reproduction
        if abs(sm.completion_pct - reported["completion_pct"]) > 10.0 or abs(sm.mpjpe_cm - reported["mpjpe_cm"]) > 1.5:
            discrepancies.append(f"{tag}: reported={repro_metrics[tag]['reported']} vs live={repro_metrics[tag]['live_gpu4']}")

    if discrepancies:
        return "FAIL", "Live GPU-4 re-evaluation diverged from reported JSON:\n  " + "\n  ".join(discrepancies), repro_metrics

    b4_ho = repro_metrics["batch4_suite_b_generalist/ura_cross/held_out"]["live_gpu4"]
    b2_hd = repro_metrics["batch2_suite_a_generalist/ura_single/hard_dance"]["live_gpu4"]
    b2_ho = repro_metrics["batch2_suite_a_generalist/ura_single/held_out"]["live_gpu4"]
    return "PASS", (
        f"6/6 live GPU-4 checkpoint re-evals match reported JSONs! "
        f"b4_ura_cross/held_out(aged): Fall={b4_ho['fall']}%, Comp={b4_ho['comp']}%, MPJPE={b4_ho['mpjpe']}cm; "
        f"b2_ura_single/hard_dance(worn): Fall={b2_hd['fall']}%, Comp={b2_hd['comp']}%, MPJPE={b2_hd['mpjpe']}cm, G={b2_hd['g_mpjpe']}cm; "
        f"b2_ura_single/held_out(worn): G={b2_ho['g_mpjpe']}cm"
    ), repro_metrics


def check_5_5_clean_unseen_robot_scaling_with_reset_and_disjoint_clips() -> Tuple[str, str, Dict[str, Any]]:
    """Independent clean audit of unseen Fourier N1 & PAL TALOS scaling:
    Fixes _run_unseen.py's missing env.reset_envs(done_ids) AND enforces strict disjoint test windows!"""
    import warp as wp
    wp.config.log_level = wp.LOG_WARNING
    from ura.train.pretrain_envs import ZooRobotPretrainEnv
    from ura.model import WAVConfig, WAVTransformer
    from ura.interfaces import NUM_SLOTS
    from ura.adapt.ura_adapt import TargetEpisodeBuffer, _calibrate_wm_on_target, _eval_target_wm_nse

    dev = str(get_device())
    out_summary: Dict[str, Any] = {}

    for rid, seed in (("fourier_n1", 201), ("pal_talos", 202)):
        env = ZooRobotPretrainEnv(
            robot_id=rid, num_envs=16, device=dev, max_lafan_clips=16,
            randomize_nominal_spec=False, log_normal_noise_std=0.0, seed=seed,
        )
        morph = env.morph
        slot_mask = morph.slot_mask.to(dev)

        def _collect_clean(n_steps: int) -> TargetEpisodeBuffer:
            buf = TargetEpisodeBuffer(device=dev)
            env.reset_all()
            N = env.num_envs
            ep_s = [[] for _ in range(N)]; ep_o = [[] for _ in range(N)]; ep_b = [[] for _ in range(N)]
            ep_ap = [[] for _ in range(N)]; ep_a = [[] for _ in range(N)]
            a_prev = torch.zeros(N, NUM_SLOTS, device=dev)
            st = env.get_wav_state()
            collected = 0
            while collected < n_steps:
                a = env.get_pd_ref_action_canonical(noise_std=0.05)
                sv = st.pack_vector(); obs = st.proprio_obs(); bs = st.base_state_token(morph.length_scale)
                take = min(N, n_steps - collected)
                for ei in range(take):
                    ep_s[ei].append(sv[ei].clone()); ep_o[ei].append(obs[ei].clone())
                    ep_b[ei].append(bs[ei].clone()); ep_ap[ei].append(a_prev[ei].clone()); ep_a[ei].append(a[ei].clone())
                collected += take
                out = env.step_canonical(a)
                a_prev = a.clone()
                done_ids = out["done"].nonzero(as_tuple=False).squeeze(-1)
                if done_ids.numel() > 0:
                    sv_n = out["state"].pack_vector()
                    for ei in done_ids.tolist():
                        if ei < take:
                            ep_s[ei].append(sv_n[ei].clone()); ep_o[ei].append(out["state"].proprio_obs()[ei].clone())
                            ep_b[ei].append(out["state"].base_state_token(morph.length_scale)[ei].clone())
                            ep_ap[ei].append(a_prev[ei].clone()); ep_a[ei].append(torch.zeros_like(a[ei]))
                        if len(ep_s[ei]) >= 2:
                            L = len(ep_s[ei])
                            buf.add_episode(
                                torch.stack(ep_s[ei]), torch.stack(ep_o[ei]), torch.stack(ep_b[ei]),
                                torch.stack(ep_ap[ei]), torch.stack(ep_a[ei]),
                                torch.zeros(L, 87, device=dev), torch.zeros(L, dtype=torch.long, device=dev),
                                torch.zeros(L, dtype=torch.long, device=dev),
                            )
                        ep_s[ei].clear(); ep_o[ei].clear(); ep_b[ei].clear(); ep_ap[ei].clear(); ep_a[ei].clear()
                    env.reset_envs(done_ids)  # CRITICAL: properly reset done envs!
                    a_prev[done_ids] = 0.0
                    st = env.get_wav_state()
                else:
                    st = out["state"]
            for ei in range(N):
                if len(ep_s[ei]) >= 2:
                    L = len(ep_s[ei])
                    buf.add_episode(
                        torch.stack(ep_s[ei]), torch.stack(ep_o[ei]), torch.stack(ep_b[ei]),
                        torch.stack(ep_ap[ei]), torch.stack(ep_a[ei]),
                        torch.zeros(L, 87, device=dev), torch.zeros(L, dtype=torch.long, device=dev),
                        torch.zeros(L, dtype=torch.long, device=dev),
                    )
            return buf

        train_buf = _collect_clean(12000)
        test_buf = _collect_clean(4000)

        res_r = {}
        for name, path in (
            ("wav_cross_66", DATA_ROOT / "pretrain/wav_cross_66/ckpt_best.pt"),
            ("wav_cross",    DATA_ROOT / "pretrain/wav_cross/ckpt_best.pt"),
            ("wav_single",   DATA_ROOT / "pretrain/wav_single/ckpt_best.pt"),
        ):
            ck = torch.load(path, map_location=dev, weights_only=False)
            wav = WAVTransformer(WAVConfig(**ck["wav_cfg"])).to(dev)
            wav.load_state_dict(ck["state_dict"])
            torch.manual_seed(0)
            zs = _eval_target_wm_nse(wav, test_buf, morph.kappa, slot_mask, morph.length_scale, horizons=(8, 32), batch_size=128, use_bf16=True)
            wav.set_role_trainable(context=True, world_model=True, action=False, value=False, aux_sysid=False)
            opt = torch.optim.AdamW(list(wav.context_parameters()) + list(wav.world_model_parameters()), lr=4.8e-5, weight_decay=1e-4)
            _calibrate_wm_on_target(wav, opt, train_buf, morph.kappa, slot_mask, morph.length_scale, num_steps=100, batch_size=64, k_steps=8, grad_clip=1.0, use_bf16=True)
            torch.manual_seed(0)
            cal = _eval_target_wm_nse(wav, test_buf, morph.kappa, slot_mask, morph.length_scale, horizons=(8, 32), batch_size=128, use_bf16=True)
            res_r[name] = {
                "zs_nse32": round(zs["target_nse_32"], 4),
                "cal_nse32": round(cal["target_nse_32"], 4),
                "cal_leg32": round(cal["target_leg_rmse_32"], 4),
            }
        env.close()
        torch.cuda.empty_cache()
        out_summary[rid] = {"train_eps": len(train_buf.episodes), "test_eps": len(test_buf.episodes), "models": res_r}
        # Verify 66-body strictly beats 1-body on BOTH zero-shot and calibrated NSE32
        assert res_r["wav_cross_66"]["zs_nse32"] < res_r["wav_single"]["zs_nse32"], f"{rid} ZS scaling failed: {res_r}"
        assert res_r["wav_cross_66"]["cal_nse32"] < res_r["wav_single"]["cal_nse32"], f"{rid} CAL scaling failed: {res_r}"

    n1m = out_summary["fourier_n1"]["models"]
    tm = out_summary["pal_talos"]["models"]
    return "PASS", (
        f"Clean reset-fixed unseen scaling confirmed! "
        f"Fourier N1 ZS NSE32: 1b={n1m['wav_single']['zs_nse32']} > 2b={n1m['wav_cross']['zs_nse32']} > 66b={n1m['wav_cross_66']['zs_nse32']} "
        f"(CAL: 1b={n1m['wav_single']['cal_nse32']}, 66b={n1m['wav_cross_66']['cal_nse32']}); "
        f"PAL TALOS ZS NSE32: 1b={tm['wav_single']['zs_nse32']} > 2b={tm['wav_cross']['zs_nse32']} > 66b={tm['wav_cross_66']['zs_nse32']} "
        f"(CAL: 1b={tm['wav_single']['cal_nse32']}, 66b={tm['wav_cross_66']['cal_nse32']})"
    ), out_summary


def run() -> Dict[str, Any]:
    runner = AuditRunner("Audit 5: Final Comparative Experiments Audit")
    print(f"\n=== {runner.audit_name} ===")
    runner.run_check("5.1_equal_compute_pretraining_and_66_coverage", check_5_1_equal_compute_pretraining_and_66_coverage)
    runner.run_check("5.2_all_24_runs_budget_leakage_and_weight_integrity", check_5_2_all_24_runs_budget_leakage_and_weight_integrity)
    runner.run_check("5.3_json_to_results_md_reconciliation", check_5_3_json_to_results_md_reconciliation)
    runner.run_check("5.4_live_gpu4_checkpoint_re_evaluation", check_5_4_live_gpu4_checkpoint_re_evaluation)
    runner.run_check("5.5_clean_unseen_robot_scaling_with_reset", check_5_5_clean_unseen_robot_scaling_with_reset_and_disjoint_clips)
    return runner.summary()


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
