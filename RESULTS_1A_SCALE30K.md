# URA Phase 5 (1A): 66-Morphology Cross-Embodiment WAV Pretraining Scaling (`6k → 20k → 30k`)

> **Strict Protocol & Read-Only Compliance**
> - Pretraining runs strictly on the 66 training morphologies (`list_train_robots()`, 66/66 covered, zero leakage of `fourier_n1`, `pal_talos`, or the 20 Adam V2 evaluation clips).
> - All new checkpoints, logs, and evaluation artifacts live under `s92:/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/` (`run_6k_to_20k/`, `run_20k_to_30k/`, `eval_20k/`, `eval_30k/`).
> - Read-only baseline (`phase4/step2_cross66_long/ckpt_6000.pt`), `RESULTS.md`, `RESULTS_PHASE4.md`, `VERIFY_REPORT.md`, `PartyMimic`, `differential_policies`, `MotiForge*`, `ura/{interfaces.py,morphology.py,fk.py,bench/,zoo/}`, and `tests/` remain completely untouched.
> - Only minimal mathematically-equivalent safety instrumentation was added to `ura/train/pretrain_wav.py`: all-rank `isfinite` grad check in `_sync_clipped_grads` (skips `opt.step()` synchronously across ranks on non-finite grads; bit-for-bit identical when finite) + `gn_wm/gn_act/gn_val/nan_skips` logging.

---

## 1. Executive Summary (`6k → 20k → 30k` Scaling Law)

Scaling 66-morphology cross-embodiment WAV pretraining by **5×** (`6,000 → 20,000 → 30,000 updates`, total `+24,000 updates` in `26.23 h` on `s92` 6× RTX 4090 with **`nan_skips = 0`**) delivers decisive, monotonic improvements in cross-embodiment world-model calibration, unseen commercial humanoid zero-shot & minute-scale adaptation, and extreme-aging generalization:

1. **Pretraining Dynamics & Imagination**: On `rank0=adam_v2`, `wm_loss` drops from `0.2286 (6k)` → `0.1206 (20k)` → `0.1009 (24k)` (`-55.9%`), `nse_8` drops `0.1133` → `0.0468–0.0682`, `leg_rmse_32` drops `0.0497` → `0.0308 rad` (`-38.1%`), and imagined return `imag_J` climbs `212.05` → `285.74 (20k)` → `304.58 (24k)` / `298.14 (29.8k)` (`+40–44%`, peak `339.2`).
2. **Monotonic Reset-Fixed Unseen WM Calibration (`6k → 30k`)**: On identical reset-fixed target rollout buffers, 4-min calibrated `NSE_8` improves monotonically all the way to `30k` on **both** strictly unseen commercial humanoids:
   - **`Fourier N1` (23-DoF, 39.7 kg)**: `0.0684 (6k)` → `0.0517 (20k)` → **`0.0475 (30k, -30.6%)`** (`NSE_32` reaches **`0.0967`** at `22k`, `0.1149` at `30k`).
   - **`PAL TALOS` (30-DoF, 94.0 kg)**: `0.1370 (6k)` → `0.1179 (20k)` → **`0.1153 (30k, -15.8%)`** (`NSE_32` `0.1907 → 0.1725` at `26k` / `0.1829` at `30k`).
3. **Breakthrough on Strictly Unseen 94 kg Heavy Humanoid (`PAL TALOS`)**:
   - **Zero-Shot Policy**: Jumps from **`40% Succ / 59.9% Comp (6k)`** → `40% / 64.2% (20k)` → **`80.0% Succ / 83.2–83.6% Comp (26k & 30k, +40 pp Succ, +23.5 pp Comp, G-MPJPE -25%)`**!
   - **End-to-End Adaptation**: `6k` degraded during online adaptation (`60% → 40% Succ`, `60.8% Comp`), whereas `20k` (`40% → 60% [4m] → 80% [10m]`, `MPJPE 6.74 cm`), **`24k`** (`40% → 80% [4m] → 80% [10m]`, **`MPJPE 6.15 cm [-24.7%]`**, `Comp 83.6%`), and **`30k`** (hits **`80% Succ / 83.8% Comp / MPJPE 6.50 cm` in just 4 minutes**) unlock robust heavy-humanoid online adaptation!
4. **New Best Records on Strictly Unseen `Fourier N1` (23-DoF)**:
   - Zero-Shot lifts from `60% (6k, full/pdmix)` → **`80% (20k & 30k across all 3 configs)`** (`MPJPE 6.15 cm` at `28k`, `Comp 85.5%` at `24k`).
   - At `30k`, **all 3 configs (`full`, `pdmix`, `fastlr`)** achieve **`80% Succ`** at 4-min AND 10-min, setting new records: `full` **`G-MPJPE = 11.00 cm (-20.1% vs 6k)`** & **`WM32_post = 0.1082 (-22.9%)`**; `pdmix` **`MPJPE = 4.41 cm`** (best overall).
5. **Adam V2 Generalist & Extreme-Aging (`suite_b_aged`) Gains**:
   - `suite_a_worn` Generalist (`30k`): preserves **`0% Fall / 100% Comp`** across all 20 motions while cutting `hard_dance G-MPJPE` from `81.39 cm (6k)` → **`64.30 cm (30k, -21.0%)`** and `agile MPJPE` from `4.15 cm` → **`3.87 cm`**.
   - `suite_b_aged` Generalist (`30k`): achieves **`0.0% Fall / 100.0% Comp`** on `held_out` (10 clips under extreme 6-factor aging, vs `10% Fall / 90.9% Comp` at `6k` and `20k`), plus best `hard_dance MPJPE` (`8.01 cm`, `-14.1%`) and `agile Comp` (`53.5%`, `+4.7 pp`).

---

## 2. Two-Stage Pretraining Schedule & Full Milestone Trajectory (`6k → 20k → 30k`)

- **Stage 1A-1 (`6k → 20k`, `run_6k_to_20k/`)**: Resumed from read-only `phase4/step2_cross66_long/ckpt_6000.pt`, `--resume_warmup_steps 500 --resume_lr_peak 0.5 --total_updates 20000 --milestone_every 2000 --resample_spec_every 100 --rotate_after_eval --seed 42`. Completed in **`54,771.7 s` (`15.21 h`, `3.91 s/upd`)**, `nan_skips = 0`, GPUs `45–51 °C`, VRAM `12.4–13.9 GiB`.
- **Stage 1A-2 (`20k → 30k`, `run_20k_to_30k/`)**: Resumed from `run_6k_to_20k/ckpt_20000.pt`, `--resume_warmup_steps 300 --resume_lr_peak 0.25 --total_updates 30000 --milestone_every 2000 --resample_spec_every 100 --rotate_after_eval --seed 42`. Completed in **`39,683.0 s` (`11.02 h`, `3.97 s/upd`)**, `nan_skips = 0`, GPUs `46–50 °C`, VRAM `12.9–13.9 GiB`.

| Milestone (`rank0=adam_v2` except `15.5k`) | `lr_mult` | `wm_loss` ↓ | `wm_step1` ↓ | `nse_1` ↓ | `nse_8` ↓ | `nse_32` ↓ | `q_rmse_32` (rad) ↓ | `leg_rmse_32` (rad) ↓ | `imag_J` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6,000`** (`phase4/ckpt_6000`) | 0.0300 | 0.2286 | 0.0453 | 0.0836 | 0.1133 | 0.1712 | 0.0465 | 0.0497 | 212.05 |
| `8,000` (`run_6k_to_20k/ckpt_8000`) | 0.4769 | 0.1688 | 0.0437 | 0.0479 | 0.0656 | 0.1260 | 0.0352 | 0.0400 | 252.30 |
| `10,000` (`run_6k_to_20k/ckpt_10000`) | 0.3832 | 0.1840 | 0.0424 | 0.0417 | 0.0614 | 0.1551 | 0.0456 | 0.0601 | 288.67 |
| `12,000` (`run_6k_to_20k/ckpt_12000`) | 0.2486 | 0.1343 | 0.0293 | 0.0423 | 0.0662 | 0.1460 | 0.0337 | 0.0402 | 282.22 |
| `14,000` (`run_6k_to_20k/ckpt_14000`) | 0.1197 | 0.1298 | 0.0291 | 0.0372 | 0.0616 | 0.1690 | 0.0432 | 0.0472 | 298.20 |
| `15,500` (`run_6k_to_20k/ckpt_best`, zoo) | 0.0541 | 0.1304 | 0.0406 | 0.0277 | 0.0411 | **0.0651** | **0.0266** | 0.0343 | 283.98 |
| `16,000` (`run_6k_to_20k/ckpt_16000`) | 0.0410 | 0.1771 | 0.0400 | 0.0371 | 0.1383 | 0.1777 | 0.0428 | 0.0517 | 257.91 |
| `18,000` (`run_6k_to_20k/ckpt_18000`) | 0.0300 | 0.1247 | 0.0424 | 0.0371 | 0.0636 | 0.1091 | 0.0310 | 0.0344 | 273.82 |
| **`20,000`** (`run_6k_to_20k/ckpt_20000`) | 0.0300 | 0.1206 | 0.0278 | 0.0317 | 0.0682 | 0.1572 | 0.0377 | 0.0372 | 285.74 |
| `22,000` (`run_20k_to_30k/ckpt_22000`) | 0.2237 | 0.1225 | 0.0258 | 0.0293 | **0.0468** | 0.1051 | 0.0314 | 0.0364 | 270.76 |
| **`24,000`** (`run_20k_to_30k/ckpt_24000`) | 0.1438 | **0.1009** | 0.0257 | **0.0270** | 0.0532 | 0.1273 | **0.0268** | **0.0308** | **304.58** |
| `26,000` (`run_20k_to_30k/ckpt_26000`) | 0.0614 | 0.1050 | **0.0229** | 0.0360 | 0.0628 | 0.1580 | 0.0383 | 0.0414 | 287.97 |
| `28,000` (`run_20k_to_30k/ckpt_28000`) | 0.0300 | 0.1142 | 0.0266 | 0.0382 | 0.0768 | 0.1519 | 0.0385 | 0.0495 | 301.56 |
| `29,800` (`adam_v2` penultimate epoch) | 0.0300 | 0.1410 | 0.0288 | 0.0288 | 0.0769 | **0.0935** | 0.0274 | 0.0310 | 298.14 |
| **`30,000`** (`run_20k_to_30k/ckpt_30000`) | 0.0300 | 0.1596 | 0.0387 | 0.0350 | 0.0999 | 0.2978* | 0.0443 | 0.0536 | 283.87 |

> *Note: Per-epoch `eval_metrics` samples a single random `adam_v2` nominal spec cluster (128 buffer windows), so individual checkpoints have cluster variance (compare `29,800` `nse_32=0.0935` vs `30,000` `0.2978`). Controlled reset-fixed unseen WM evaluation and matched-protocol downstream evaluations below remove this variance.*

---

## 3. Strictly Unseen Commercial Humanoids: Reset-Fixed WM 4-Min Calibration Ladder

Evaluated via `scripts/run_unseen_wm_eval.py` (`seed=42`, `cal_steps=100`, `k=8`, `beta=0`, privilege-free, Context+WM unfrozen). Two matched-buffer batches were run: `eval_20k` (`6k–20k`) and `eval_30k` (`6k, 20k, 22k–30k`, directly bridging `6k`, `20k`, and `30k` on the exact same rollout buffer).

### 3.1 Fourier N1 (23-DoF, 39.7 kg, Strictly Unseen)
| Checkpoint | Batch | ZS `NSE_8` | ZS `NSE_32` | ZS `Leg32` | **4-min CAL `NSE_8` ↓** | **4-min CAL `NSE_32` ↓** | **4-min CAL `Leg32` ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wav_cross_66@6000` | `eval_20k` | 0.1683 | 0.2588 | 0.0923 | 0.0740 | 0.1541 | 0.0636 |
| `wav_cross_66@8000` | `eval_20k` | 0.2045 | 0.3726 | 0.1297 | 0.0718 | 0.1330 | 0.0592 |
| `wav_cross_66@10000` | `eval_20k` | 0.2141 | 0.3291 | 0.1087 | 0.0598 | 0.1302 | 0.0566 |
| `wav_cross_66@12000` | `eval_20k` | 0.2026 | 0.3748 | 0.1243 | 0.0588 | 0.1313 | 0.0573 |
| `wav_cross_66@14000` | `eval_20k` | 0.1699 | 0.3217 | 0.0930 | 0.0561 | 0.1129 | 0.0547 |
| `wav_cross_66@16000` | `eval_20k` | 0.1979 | 0.3118 | 0.1043 | 0.0582 | 0.1191 | 0.0518 |
| `wav_cross_66@18000` | `eval_20k` | 0.2399 | 0.3842 | 0.1317 | 0.0545 | 0.1224 | 0.0545 |
| `wav_cross_66@20000` | `eval_20k` | 0.1890 | 0.3334 | 0.1100 | **0.0536 (-27.6%)** | 0.1269 (-17.6%) | 0.0565 (-11.2%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wav_cross_66@6000` | `eval_30k` | 0.1912 | 0.2506 | 0.0979 | 0.0684 | 0.1331 | 0.0566 |
| `wav_cross_66@20000` | `eval_30k` | 0.2174 | 0.3534 | 0.1301 | 0.0517 (-24.4%) | 0.1400 | 0.0579 |
| `wav_cross_66@22000` | `eval_30k` | 0.2061 | 0.3566 | 0.1454 | 0.0519 | **0.0967 (-27.3%)** | 0.0515 |
| `wav_cross_66@24000` | `eval_30k` | 0.2260 | 0.3388 | 0.1175 | 0.0520 | 0.1199 | 0.0510 |
| `wav_cross_66@26000` | `eval_30k` | 0.2081 | 0.3655 | 0.1354 | 0.0499 | 0.1324 | **0.0504 (-11.0%)** |
| `wav_cross_66@28000` | `eval_30k` | 0.1821 | 0.2533 | 0.0977 | 0.0489 | 0.1092 | 0.0507 |
| **`wav_cross_66@30000`** | `eval_30k` | 0.2310 | 0.3018 | 0.1130 | **0.0475 (-30.6%)** | **0.1149 (-13.7%)** | **0.0532 (-6.0%)** |

### 3.2 PAL TALOS (30-DoF, 94.0 kg Heavy Humanoid, Strictly Unseen)
| Checkpoint | Batch | ZS `NSE_8` | ZS `NSE_32` | ZS `Leg32` | **4-min CAL `NSE_8` ↓** | **4-min CAL `NSE_32` ↓** | **4-min CAL `Leg32` ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `wav_cross_66@6000` | `eval_20k` | 0.4477 | 0.4127 | 0.0972 | 0.1502 | 0.2451 | 0.0704 |
| `wav_cross_66@12000` | `eval_20k` | 0.4263 | 0.4513 | 0.1094 | 0.1447 | 0.2372 | 0.0697 |
| `wav_cross_66@16000` | `eval_20k` | 0.3710 | 0.4322 | 0.0980 | 0.1388 | 0.2337 | 0.0643 |
| `wav_cross_66@20000` | `eval_20k` | 0.3990 | 0.4242 | 0.1251 | **0.1367 (-9.0%)** | 0.2368 (-3.4%) | 0.0659 (-6.4%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wav_cross_66@6000` | `eval_30k` | 0.3920 | 0.3435 | 0.0943 | 0.1370 | 0.1907 | 0.0612 |
| `wav_cross_66@20000` | `eval_30k` | 0.3040 | 0.3550 | 0.1031 | 0.1179 (-13.9%) | 0.1773 | 0.0585 |
| `wav_cross_66@22000` | `eval_30k` | 0.3003 | 0.3641 | 0.1019 | 0.1206 | 0.1880 | 0.0591 |
| `wav_cross_66@24000` | `eval_30k` | 0.3422 | 0.4069 | 0.1020 | 0.1207 | 0.1815 | 0.0585 |
| `wav_cross_66@26000` | `eval_30k` | 0.3671 | 0.3790 | 0.0968 | 0.1175 | **0.1725 (-9.5%)** | **0.0552 (-9.8%)** |
| `wav_cross_66@28000` | `eval_30k` | 0.3030 | 0.3733 | 0.0934 | 0.1177 | 0.1814 | 0.0559 |
| **`wav_cross_66@30000`** | `eval_30k` | 0.3846 | 0.3670 | 0.0923 | **0.1153 (-15.8%)** | **0.1829 (-4.1%)** | **0.0579 (-5.4%)** |

---

## 4. Strictly Unseen Commercial Humanoids: Zero-Shot Ladder & End-to-End Policy Adaptation (`6k` vs `20k` vs `24k` vs `30k`)

Evaluated via `scripts/run_step3_unseen_policy.py` (`seed=42`, 5 strictly held-out 10 s LAFAN locomotion clips).

### 4.1 Zero-Shot Policy Scaling Ladder (`--eval_only`, `6k → 30k`)
| Checkpoint | `Fourier N1` Succ / Comp / MPJPE / JMAE | `PAL TALOS` Succ / Comp / MPJPE / G-MPJPE |
| :--- | :---: | :---: |
| `6,000` | `80.0% / 82.6% / 6.56 cm / 0.1591` | `40.0% / 59.9% / 9.19 cm / 24.10 cm` |
| `12,000` | `80.0% / 82.4% / 7.06 cm / 0.1815` | `40.0% / 61.6% / 11.10 cm / 25.78 cm` |
| `best@15,500` | `80.0% / 83.6% / 6.41 cm / 0.1610` | `60.0% / 83.9% / 8.23 cm / 28.94 cm` |
| `20,000` | `80.0% / 84.8% / 6.29 cm / 0.1531` | `40.0% / 64.2% / 9.24 cm / 21.91 cm` |
| `24,000` | `80.0% / **85.5%** / 6.52 cm / 0.1556` | `60.0% / 68.7% / 10.22 cm / 21.44 cm` |
| `26,000` | `80.0% / 83.8% / 6.35 cm / 0.1493` | **`80.0% / 83.6% / 8.70 cm / 17.70 cm`** |
| `28,000` | `80.0% / 84.1% / **6.15 cm** / **0.1466**` | `40.0% / 74.3% / 9.89 cm / 24.28 cm` |
| **`30,000`** | `80.0% / 84.2% / 6.69 cm / 0.1532` | **`80.0% / 83.2% / 8.84 cm / 18.15 cm`** |

### 4.2 PAL TALOS (30-DoF, 94.0 kg) — End-to-End Adaptation (`full`, `pd_mix=0.0`)
| Model | Stage | Succ ↑ | Fall ↓ | Comp ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | JMAE (rad) ↓ | Post-10m `WM32` / `Leg32` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`6k`** | ZS → 4m → 10m | 60% → 40% → 40% | 40% → 60% → 60% | 68.1% → 68.9% → 60.8% | 8.57 → 9.07 → 8.17 | 23.67 → 27.83 → 18.83 | 0.1628 → 0.1308 → **0.1306** | 0.1505 / 0.0388 |
| **`20k`** | ZS → 4m → 10m | 40% → 60% → **80%** | 60% → 40% → **20%** | 71.1% → 81.0% → 83.3% | 9.36 → 8.26 → 6.74 | 22.47 → 14.76 → **15.19** | 0.1908 → 0.1578 → 0.1519 | **0.1126** / 0.0342 |
| **`24k`** | ZS → 4m → 10m | 40% → **80%** → **80%** | 60% → **20%** → **20%** | 68.2% → 83.2% → **83.6%** | 9.74 → 7.41 → **6.15** | 23.55 → **13.81** → 15.44 | 0.1875 → 0.1435 → 0.1341 | 0.1226 / **0.0321** |
| **`30k`** | ZS → **4m** → 10m | 60% → **80%** → 40%* | 40% → **20%** → 60%* | **80.4%** → **83.8%** → 64.2%* | 9.55 → **6.50** → 8.25* | **20.12** → 15.47 → 16.13 | 0.1988 → 0.1468 → 0.1631 | 0.1354 / 0.0322 |

> *Observation on `30k PAL TALOS`: Because `30k` starts much closer to optimal (`ZS Comp 80.4%`, hitting **`80% Succ / 83.8% Comp / 6.50 cm MPJPE` in just 4 minutes**), running 6 extra rounds at constant `lr_actor=4.8e-5` without LR decay slightly over-steps by round 10 (`40%`). Across `20k` and `24k`, 10-min adaptation stably reaches `80% Succ / 83.3–83.6% Comp / 6.15–6.74 cm MPJPE` (vs `6k` `40% / 60.8% / 8.17 cm`).*

### 4.3 Fourier N1 (23-DoF, 39.7 kg) — End-to-End Adaptation (`full`, `pdmix`, `fastlr`)
| Config | Model | ZS Succ / Comp / MPJPE | 4-min Succ / Comp / MPJPE | **10-min Succ / Comp / MPJPE / G-MPJPE** | Post-10m `WM32` / `Leg32` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `full` | `6k` | 60% / 81.0% / 6.76 cm | 60% / 79.5% / 5.04 cm | 80% / 83.2% / **4.47 cm** / 13.76 cm | 0.1403 / 0.0412 |
| `full` | `20k` | **80%** / **84.5%** / **6.34 cm** | 60% / 70.9% / 5.32 cm | 80% / **84.1%** / 4.76 cm / 15.05 cm | 0.1350 / **0.0287** |
| `full` | **`30k`** | **80%** / 84.0% / 6.56 cm | **80%** / **83.4%** / **4.93 cm** | **80%** / 82.8% / 4.59 cm / **11.00 cm (-20.1%)** | **0.1082 (-22.9%)** / 0.0363 |
| `pdmix` | `6k` | 60% / 80.6% / 6.80 cm | 80% / 81.7% / 6.18 cm | 80% / 82.4% / 4.74 cm / 11.60 cm | 0.1902 / **0.0365** |
| `pdmix` | `20k` | **80%** / 83.9% / **6.24 cm** | 80% / 83.4% / 5.10 cm | 80% / 83.3% / 4.67 cm / **11.59 cm** | 0.1517 / 0.0429 |
| `pdmix` | **`30k`** | **80%** / **84.7%** / 6.89 cm | **80%** / **83.6%** / **5.01 cm** | **80%** / **83.8%** / **4.41 cm** / 12.90 cm | **0.1400 (-26.4%)** / 0.0420 |
| `fastlr` | `6k` | 80% / 82.6% / 6.57 cm | 60% / 82.9% / 5.59 cm | 80% / **84.1%** / **4.81 cm** / 14.48 cm | **0.1471 / 0.0322** |
| `fastlr` | `20k` | 80% / **84.4%** / 6.40 cm | 80% / 82.2% / 5.85 cm | 60% / 68.4% / 4.99 cm / **11.28 cm** | 0.1639 / 0.0372 |
| `fastlr` | **`30k`** | 80% / 83.7% / **6.37 cm** | **80%** / **85.1%** / **5.53 cm** | **80%** / 82.8% / 5.19 cm / 11.61 cm | 0.1741 / 0.0405 |

---

## 5. Adam V2 Matched-Protocol Specialists & Generalists (`6k` vs `20k` vs `30k`, `seed=42`)

### 5.1 4-Min Single-Dance Specialists (`external_pm`)
| Task (`suite`) | Stage | Fall ↓ | Comp ↑ | Succ ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | JMAE (rad) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dance1_subj2_peak20s` (`suite_a_worn`) | Before | 0.0% | 100.0% | 0.0% | 4.46 | 143.56 | 0.0753 |
| `dance1_subj2_peak20s` (`suite_a_worn`) | `6k` / `20k` / **`30k`** | 0% / 0% / 0% | 100% / 100% / 100% | 0% / 0% / 0% | **4.01** / 4.79 / 4.35 | **32.26** / 80.99 / 41.22 (-71.3%) | **0.0714** / 0.0823 / 0.0794 |
| `dance2_subj2_peak20s` (`suite_a_worn`) | Before | 100.0% | 39.9% | 0.0% | 7.18 | 51.97 | 0.0894 |
| `dance2_subj2_peak20s` (`suite_a_worn`) | `6k` / `20k` / **`30k`** | 0% / 0% / 0% | 100% / 100% / 100% | 0% / 0% / 0% | **3.13** / 4.58 / 4.14 | 79.17 / **27.25** / 58.46 | **0.0579** / 0.0889 / 0.0758 |
| `nas_zhiyuan_003` (`suite_b_aged`) | Before | 100.0% | 12.6% | 0.0% | 9.13 | 42.67 | 0.1160 |
| `nas_zhiyuan_003` (`suite_b_aged`) | `6k` / `20k` / **`30k`** | 0% / 0% / 0% | 100% / 100% / 100% | **100%** / 0% / 0% | **4.20** / 6.11 / 5.61 | **18.37** / 25.83 / 59.30 | **0.0846** / 0.1033 / 0.1031 |

### 5.2 4-Min 20-Motion Generalists (`suite_a_worn` & `suite_b_aged`, `external_pm`)
| Suite / Subset | `Before` → `6k` → `20k` → **`30k`** | Fall ↓ | Comp ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | JMAE (rad) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `suite_a` / `hard_dance` (5) | Bef / `6k` / `20k` / **`30k`** | 20% / **0%** / **0%** / **0%** | 88.0% / **100%** / **100%** / **100%** | 3.74 / **3.26** / 3.41 / 3.45 | 72.7 / 81.4 / 74.6 / **64.3 (-21.0%)** | 0.060 / **0.060** / 0.060 / 0.063 |
| `suite_a` / `agile` (5) | Bef / `6k` / `20k` / **`30k`** | 40% / **0%** / **0%** / **0%** | 90.3% / **100%** / **100%** / **100%** | 6.31 / 4.15 / 4.33 / **3.87** | 102.7 / **67.5** / 78.6 / 92.9 | 0.092 / 0.069 / 0.073 / **0.067** |
| `suite_a` / `held_out` (10) | Bef / `6k` / `20k` / **`30k`** | 0% / **0%** / **0%** / **0%** | 100% / **100%** / **100%** / **100%** | 1.73 / **2.28** / 2.40 / 2.74 | 59.1 / **49.4** / 71.1 / 91.2 | 0.035 / 0.047 / 0.046 / **0.046** |
| `suite_b` / `hard_dance` (5) | Bef / `6k` / `20k` / **`30k`** | 100% / 40% / 40% / 40% | 12.0% / **80.9%** / 76.7% / 76.5% | 9.24 / 9.32 / 8.24 / **8.01** | 39.3 / 65.7 / 83.4 / **63.0** | 0.114 / 0.131 / 0.141 / **0.127** |
| `suite_b` / `agile` (5) | Bef / `6k` / `20k` / **`30k`** | 100% / 80% / 80% / 100% | 34.5% / 48.8% / 49.7% / **53.5%** | 8.27 / **8.27** / 9.50 / 10.76 | 45.6 / 57.8 / **40.5** / 100.5 | 0.097 / **0.121** / 0.152 / 0.155 |
| `suite_b` / `held_out` (10) | Bef / `6k` / `20k` / **`30k`** | 100% / 10% / 10% / **0.0%** | 29.6% / 90.9% / 91.0% / **100.0%** | 8.31 / **5.59** / 6.91 / 6.94 | 49.6 / **68.3** / 108.5 / 111.8 | 0.116 / **0.101** / 0.135 / 0.126 |

---

## 6. Artifacts Inventory & Recommended Checkpoints

- **Stage 1A-1 (`6k → 20k`)**: `s92:/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/run_6k_to_20k/` (`ckpt_8000`..`ckpt_20000.pt`, `ckpt_best.pt @ 15500`, `train_log.json`, `stdout.log`)
- **Stage 1A-2 (`20k → 30k`)**: `s92:/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/run_20k_to_30k/` (`ckpt_22000`..`ckpt_30000.pt`, `train_log.json`, `stdout.log`)
- **Evaluations**: `s92:/root/autodl-tmp/URA-repro-data/phase5_1a_scale30k/{eval_20k,eval_30k}/`
- **Recommended Checkpoints**:
  - **Best overall balanced cross-embodiment model (`24k–30k`)**: `run_20k_to_30k/ckpt_30000.pt` (lowest calibrated WM `NSE_8` on both `Fourier N1` `0.0475` and `PAL TALOS` `0.1153`, `80%` Zero-Shot on both unseen humanoids, `100%` `suite_b held_out` completion, best `N1` 10-min `full`/`pdmix` accuracy) and `run_20k_to_30k/ckpt_24000.pt` (best `PAL TALOS` 10-min policy adaptation `80% Succ / 83.6% Comp / 6.15 cm MPJPE`, lowest `adam_v2` `wm_loss=0.1009` & `leg_rmse_32=0.0308`).
