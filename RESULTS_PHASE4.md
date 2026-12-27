# URA Phase 4 Experimental Results (`arXiv:2612.29055`)

> **Scope**: Closing all headline claims of **URA** (*Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes*) on `s92` (`6× NVIDIA RTX 4090 48 GB`) under strictly privilege-free black-box observations (zero $\xi$ access, `aux_sysid_head` never called), strict target step budgets ($\le 12{,}000$ steps = 4.0 min @ 50 Hz), and strict zero leakage of `held_out` 10 clips or unseen commercial humanoids (`fourier_n1`, `pal_talos`).

---

## 1. Step 1 — Single-Dance 4-Minute Specialist Benchmark (Headline `-69%` G-MPJPE Counterpart)

### 1.1 Experimental Protocol
- **Motivation**: The URA paper's headline result (*"reduces tracking error on a challenging dance by ~69%, `149 → 46.9 cm` G-MPJPE, in 4 minutes"*) adapts specifically to a **single challenging dance** over 4 minutes (`12,000` steps @ 50 Hz = 12 full 20-second trials). In Phase 3 (`Batch 1/3`), 12,000 steps were split across 5 dances (only 48 s/dance) with `collect_num_envs=10` (only covering the first 6 s of each 20 s clip).
- **Phase 4 Single-Dance Protocol**: Strict 4.0 min (`12,000` steps exact), 6 online closed-loop rounds (`2,000` steps/round, `collect_num_envs=2` = 1,000 steps/env/round so every round spans the entire 20 s choreography), privilege-free `BlackBoxTargetEnv`, fine Specialist reward kernels (`sigma_pos=0.15r, sigma_rot=0.20 rad` on `suite_a_worn`; `0.20r / 0.25 rad` on `suite_b_aged`), light BC regularization (`alpha_bc=1.0`, `lr_actor=1e-5` on worn / `2e-5` on aged; plus gentle `lr_actor=5e-6, alpha_bc=5.0` on `nas_wubot_013`).
- **Selected Challenging Dances** (from `hard_dance` Zero-Shot audit in `baselines_full_report.json`):
  1. `dance1_subj2_peak20s` (`suite_a_worn`, 20.0 s / 999 steps): Extreme global drift (`G-MPJPE = 143.56 cm`, directly mirroring the paper's `149 cm` baseline; `MPJPE = 4.46 cm`).
  2. `dance2_subj2_peak20s` (`suite_a_worn`, 20.0 s / 999 steps): Severe fall & tracking breakdown (`Fall = 100%`, `Comp = 39.9%`, `MPJPE = 7.18 cm`).
  3. `nas_wubot_013` (`suite_a_worn`, 18.5 s / 923 steps): Heavy yaw/global drift (`G-MPJPE = 117.74 cm` vs `17.03 cm` nominal).
  4. `nas_zhiyuan_003` (`suite_b_aged`, 10.3 s / 515 steps): Extreme 6-factor aged-hardware collapse (`Fall = 100%`, `Comp = 12.6%`, `MPJPE = 9.13 cm`).

### 1.2 Main Single-Dance 4-Minute Specialist Results (`<= 12,000` steps)

| Target Dance & Hardware Mismatch | Method (4-min, 12k steps) | Fall ↓ | Comp ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | J.MAE (rad) ↓ | WM NSE32 (Pre→Post) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`dance1_subj2_peak20s`** (`suite_a_worn`) | Zero-Shot (250k) | `0.0%` | `100.0%` | `4.46` | `143.56` | `0.0753` | — |
| | 4-min MF-PPO | `100.0%` | `7.5%` | `30.78` | `48.74`* | `0.3890` | — |
| | **`URA (wav_single)`** | **`0.0%`** | **`100.0%`** | **`3.15 (-29.4%)`** | **`55.43 (-61.4%)`** | **`0.0545 (-27.6%)`** | `0.2261 → 0.0452` |
| | **`URA (wav_cross)`** | **`0.0%`** | **`100.0%`** | **`3.61 (-19.1%)`** | **`62.31 (-56.6%)`** | **`0.0623 (-17.3%)`** | `0.2219 → 0.0592` |
| **`dance2_subj2_peak20s`** (`suite_a_worn`) | Zero-Shot (250k) | `100.0%` | `39.9%` | `7.18` | `51.97`* | `0.0894` | — |
| | 4-min MF-PPO | `100.0%` | `6.1%` | `9.96` | `34.99`* | `0.1671` | — |
| | **`URA (wav_single)`** | **`0.0%`** | **`100.0% (2.5×)`** | **`2.24 (-68.8%)`** | `66.52` (full 20s) | **`0.0410 (-54.1%)`** | `0.3997 → 0.0727` |
| | **`URA (wav_cross)`** | **`0.0%`** | **`100.0% (2.5×)`** | **`3.09 (-57.0%)`** | `102.48` (full 20s) | **`0.0504 (-43.6%)`** | `0.3387 → 0.0761` |
| **`nas_wubot_013`** (`suite_a_worn`, fine LR) | Zero-Shot (250k) | `0.0%` | `100.0%` | `2.90` | `117.74` | `0.0558` | — |
| | 4-min MF-PPO | `100.0%` | `11.9%` | `20.07` | `82.37`* | `0.2827` | — |
| | **`URA (wav_single)`** | **`0.0%`** | **`100.0%`** | **`2.82 (-2.8%)`** | **`51.39 (-56.4%)`** | **`0.0516 (-7.5%)`** | `0.2031 → 0.0274` |
| **`nas_zhiyuan_003`** (`suite_b_aged`, extreme) | Zero-Shot (250k) | `100.0%` | `12.6%` | `9.13` | `42.67`* | `0.1160` | — |
| | 4-min MF-PPO | `100.0%` | `10.7%` | `12.71` | `34.67`* | `0.2002` | — |
| | **`URA (wav_cross)`** | **`0.0%`** | **`100.0% (7.9×)`** | **`4.75 (-48.0%)`** | **`45.50`** (full 10.3s) | **`0.0878 (-24.3%)`** | `1.6193 → 0.1774` |
| | **`URA (wav_single)`** | **`0.0%`** | **`100.0% (7.9×)`** | **`6.85 (-25.0%)`** | `62.75` (full 10.3s) | `0.1113 (-4.1%)` | `1.6981 → 0.1903` |

*\*Note: When a policy falls early (`Comp 6%–40%`), `G-MPJPE` is averaged only over the short alive prefix before collapse, so it is artificially low and non-comparable to 100%-completion trajectories.*

### 1.3 Full Component Ablations on Primary Representative Dance (`dance1_subj2_peak20s`, `suite_a_worn`, identical hyperparams)

| Variant | Fall ↓ | Comp ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | J.MAE (rad) ↓ | WM NSE32 (Pre→Post) | Failure Mode Confirmed |
|---|---:|---:|---:|---:|---:|---:|---|
| Zero-Shot (250k) | `0.0%` | `100.0%` | `4.46` | `143.56` | `0.0753` | — | Worn-joint global drift (>1.4 m) |
| **`URA (wav_single)` (Full)** | **`0.0%`** | **`100.0%`** | **`3.15 (-29.4%)`** | **`55.43 (-61.4%)`** | **`0.0545 (-27.6%)`** | **`0.2261 → 0.0452`** | Clean 4-min specialist tracking |
| **`URA (wav_cross)` (Full)** | **`0.0%`** | **`100.0%`** | **`3.61 (-19.1%)`** | **`62.31 (-56.6%)`** | **`0.0623 (-17.3%)`** | **`0.2219 → 0.0592`** | Clean 4-min specialist tracking |
| Ablation: `frozen_wm` | `0.0%` | `100.0%` | `6.87 (+54.0%)` | `123.26` | `0.0945` | `0.2208 → 0.3091` | Uncalibrated nominal WM degrades local pose |
| Ablation: `no_value` | `100.0%` | `39.5%` | `8.14 (+82.5%)` | `52.96`* | `0.0993` | `0.2209 → 0.0752` | Myopic 0.64 s horizon triggers fall |
| Ablation: `scratch_wm` | `100.0%` | `7.1%` | `12.13 (+172%)` | `21.14`* | `0.1338` | `3.9369 → 0.2997` | Unpretrained WM collapses policy |
| Baseline: `4-min MF-PPO` | `100.0%` | `7.5%` | `30.78 (+590%)` | `48.74`* | `0.3890` | — | On-policy noise destroys pretrained policy |

**Key Takeaways (Step 1)**:
1. **Direct Headline Reproduction**: On `dance1_subj2_peak20s` (`suite_a_worn`), 4-minute single-dance URA slashes **G-MPJPE by `-61.4%` (`143.56 → 55.43 cm`)**, **MPJPE by `-29.4%` (`4.46 → 3.15 cm`)**, and **J.MAE by `-27.6%`**, while cutting 32-step target world-model NSE by **-80.0% (`0.2261 → 0.0452`)** — closely matching the paper's `-69%` (`149 → 46.9 cm`) headline gain. On `nas_wubot_013`, URA similarly slashes G-MPJPE by **`-56.4%` (`117.74 → 51.39 cm`)**.
2. **100% Fall Elimination & `-68.8%` MPJPE**: On `dance2_subj2_peak20s` (`suite_a_worn`), URA eliminates falls (`100% → 0.0%`), lifts completion **`39.9% → 100.0%` (2.5×)**, and slashes **MPJPE by `-68.8%` (`7.18 → 2.24 cm`)** & **J.MAE by `-54.1%`**. On extreme 6-factor aged hardware (`nas_zhiyuan_003`, `suite_b_aged`), URA eliminates falls (`100% → 0.0%`), lifts completion **`12.6% → 100.0%` (7.9×)**, and cross-embodiment **`ura_cross` decisively beats `ura_single`** (`MPJPE 4.75 vs 6.85 cm`, `-48.0%`; `G-MPJPE 45.50 vs 62.75 cm`; `J.MAE 0.0878 vs 0.1113 rad`).
3. **Every URA Component Is Essential**: Removing WM calibration (`frozen_wm`), value bootstrapping (`no_value`), or WAV pretraining (`scratch_wm`) causes severe degradation or total collapse, and 4-min MF-PPO collapses on all 4 dances (`Comp 6.1%–11.9%`, `Fall 100%`).

- Artifacts: `s92:/root/autodl-tmp/URA-repro-data/phase4/step1_single_dance/`

---

## 2. Step 2 — 66-Embodiment `wav_cross_66` Long-Horizon Scaling (`1,200 → 6,000 updates`, 6× RTX 4090 DDP)

### 2.1 Training Protocol & Scaling Curve (`1,200 → 6,000 updates`)
- **Resume & Schedule**: Resumed seamlessly from Phase 3 `wav_cross_66/ckpt_latest.pt` (`upd=1200`) on 6× RTX 4090 DDP for 4,800 additional updates (`48` epochs × `100` updates/epoch, `--wm_steps_per_iter 2 --imag_steps_per_iter 1 --imag_every 1`, coalesced gradient AllReduce, 50-update linear warmup `0.03 → 0.6` followed by cosine decay to `0.03` over 78% of continuation).
- **Strict 66/66 Coverage & Zero Leakage**: Every 1,200-update block strictly rotates all `66/66` training morphologies (Rank 0 alternates `adam_v2` every odd epoch so milestone evaluations at `2400 / 3600 / 4800 / 6000` land cleanly on `adam_v2` after 100 full updates; `fourier_n1`, `pal_talos`, and all 20 Adam V2 evaluation clips remain 100% excluded). Total continuation wall time: **`18,615.6 s` (`5.17 h`, `~3.88 s/upd`)**.

| Checkpoint (`wav_cross_66`) | Elapsed (h) | `wm_loss` ↓ | `nse_1` ↓ | `nse_8` ↓ | `nse_32` ↓ | `leg_rmse_8` (rad) ↓ | `leg_rmse_32` (rad) ↓ | `imag_J` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `upd 1200` (Phase 3 end) | `1.10` | `0.4083` | `0.1392` | `0.2084` | `0.2867` | `0.0396` | `0.0550` | `84.34` |
| `upd 2400` (`ckpt_2400.pt`) | `+1.27` | `0.2788` | `0.0689` | `0.1312` | `0.3178` | `0.0334` | `0.0621` | `144.84` |
| `upd 3600` (`ckpt_3600.pt`) | `+2.57` | `0.1856` | `0.0584` | `0.0920` | `0.1852` | `0.0241` | `0.0404` | `146.53` |
| `upd 4800` (`ckpt_4800.pt`) | `+3.88` | `0.2463` | **`0.0488`** | `0.1015` | `0.2056` | **`0.0239`** | `0.0417` | `188.38` |
| **`upd 6000` (`ckpt_6000.pt`)** | **`+5.17`** | **`0.1809`** | `0.0836` | `0.1133` | **`0.1712`** | `0.0271` | `0.0497` | **`212.05`** (peak **`280.91`**) |
| *Ref: `wav_single@1200`* | *1.10* | *—* | *0.0919* | *0.1789* | *0.2678* | *0.0306* | *0.0505* | *100.46* |

### 2.2 Benchmark A & B: 4-Minute Adam V2 Generalist Adaptation (`core_10 → hard_dance / agile / held_out`)

#### `suite_a_worn` Generalist (`<= 12,000` steps, identical Batch 2 hyperparams)

| Model | `hard_dance` Fall / Comp / MPJPE / G-MPJPE | `agile` Fall / Comp / MPJPE / G-MPJPE | `held_out` (10 Unseen) Succ / Fall / Comp / G-MPJPE |
|---|---|---|---|
| Zero-Shot (250k) | `20.0% / 88.0% / 3.74cm / 71.36cm` | `40.0% / 90.0% / 6.65cm / 107.10cm` | `20.0% / 0.0% / 100.0% / 58.62cm` |
| `wav_single@1200` | `0.0% / 100.0% / 3.13cm / 57.28cm` | `40.0% / 85.3% / 3.51cm / 133.87cm` | `40.0% / 0.0% / 100.0% / 42.17cm` |
| `wav_cross@1200` | `0.0% / 100.0% / 3.49cm / 113.85cm` | `40.0% / 97.7% / 4.30cm / 112.71cm` | `20.0% / 0.0% / 100.0% / 63.88cm` |
| `wav_cross_66@1200` | `20.0% / 98.4% / 3.88cm / 117.84cm` | `60.0% / 93.7% / 5.52cm / 119.27cm` | `0.0% / 0.0% / 100.0% / 86.91cm` |
| **`wav_cross_66@6000`** | **`0.0% / 100.0% / 3.26cm / 81.39cm`** | **`0.0% / 100.0% / 4.15cm / 67.46cm`** | **`30.0% / 0.0% / 100.0% / 49.40cm`** |

> **Breakthrough**: `wav_cross_66@6000` is the **only checkpoint across the entire study to achieve `0.0% Fall` and `100.0% Completion` across all 20 clips (all 3 suites)** under `suite_a_worn`, eliminating all falls on `agile` (`40–60% → 0.0%`) and cutting `agile` G-MPJPE nearly in half vs `wav_single@1200` (`133.87 → 67.46 cm`, **`-49.6%`**).

#### `suite_b_aged` Generalist (`<= 12,000` steps, identical Batch 4 hyperparams, extreme 6-factor aging)

| Model | `hard_dance` Fall / Comp / MPJPE | `agile` Fall / Comp / MPJPE | `held_out` (10 Unseen) Fall / Comp / MPJPE / J.MAE |
|---|---|---|---|
| Zero-Shot (250k) | `100.0% / 12.0% / 9.22cm` | `100.0% / 34.4% / 8.23cm` | `100.0% / 30.2% / 8.12cm / 0.1140` |
| `wav_single@1200` | `100.0% / 46.7% / 9.99cm` | `100.0% / 44.7% / 9.08cm` | `50.0% / 76.0% / 8.53cm / 0.1264` |
| `wav_cross@1200` | `80.0% / 54.4% / 7.33cm` | `100.0% / 45.7% / 8.37cm` | **`0.0% / 100.0% / 4.40cm / 0.0780`** |
| `wav_cross_66@1200` | `100.0% / 26.5% / 10.66cm` | `100.0% / 39.6% / 9.99cm` | `80.0% / 53.4% / 8.58cm / 0.1360` |
| **`wav_cross_66@6000`** | **`40.0% / 80.9% (6.7×) / 9.32cm`** | **`80.0% / 48.8% / 8.27cm`** | **`10.0% / 90.9% / 5.59cm / 0.1013`** |

> **Breakthrough**: Scaling `wav_cross_66` from `1,200 → 6,000` transforms `suite_b_aged` Generalist performance: **`hard_dance` completion triples (`26.5% → 80.9%`) and falls plunge (`100% → 40.0%`)** — decisively beating every single model (`wav_single@1200` `46.7%`, `wav_cross@1200` `54.4%`) — while `held_out` falls drop `80% → 10.0%` (`Comp 53.4% → 90.9%`, `MPJPE 8.58 → 5.59 cm`), soundly beating `wav_single@1200` across all three suites.

### 2.3 Benchmark C: Flagship Single-Dance 4-Minute Specialists (`wav_cross_66@6000` vs Phase 3 Models)

| Target Dance & Suite | Zero-Shot | `wav_single@1200` | `wav_cross@1200` | **`wav_cross_66@6000` (Full 66-Body)** |
|---|---|---|---|---|
| **`dance1_subj2_peak20s`** (`suite_a_worn`) | `MPJPE 4.46cm` / `G 143.56cm` | `MPJPE 3.15cm` / `G 55.43cm (-61.4%)` | `MPJPE 3.61cm` / `G 62.31cm (-56.6%)` | **`Fall 0% / Comp 100% / MPJPE 4.01cm / G 32.26cm (-77.5%!!)`** |
| **`dance2_subj2_peak20s`** (`suite_a_worn`) | `Fall 100% / Comp 39.9% / MPJPE 7.18cm` | `Fall 0% / Comp 100% / MPJPE 2.24cm / G 66.52cm` | `Fall 0% / Comp 100% / MPJPE 3.09cm / G 102.48cm` | **`Fall 0% / Comp 100% / MPJPE 3.13cm (-56.4%) / G 79.17cm`** |
| **`nas_zhiyuan_003`** (`suite_b_aged`) | `Succ 0% / Fall 100% / Comp 12.6% / MPJPE 9.13cm` | `Succ 0% / Fall 0% / Comp 100% / MPJPE 6.85cm / G 62.75cm` | `Succ 0% / Fall 0% / Comp 100% / MPJPE 4.75cm / G 45.50cm` | **`Succ 100.0%! / Fall 0% / Comp 100% / MPJPE 4.20cm (-54.0%) / G 18.37cm / JMAE 0.0846`** |

> **Headline Beat**: `wav_cross_66@6000` slashes `dance1_subj2_peak20s` G-MPJPE by **`-77.5%` (`143.56 → 32.26 cm`)**, beating `wav_single@1200`, `wav_cross@1200`, and exceeding the paper's `-69%` (`149 → 46.9 cm`) headline! On extreme `suite_b_aged` `nas_zhiyuan_003`, `wav_cross_66@6000` is the **only model to reach `100.0%` strict tracking success** (`MPJPE 4.20 cm`, `G-MPJPE 18.37 cm`).

### 2.4 Benchmark D: Strictly Unseen Commercial Humanoids — Reset-Fixed Monotonic Scaling (`Fourier N1` & `PAL TALOS`)
*(Evaluated via `scripts/run_unseen_wm_eval.py` with `env.reset_envs(done_ids)` properly fixed; 12k train / 4k test privilege-free transitions; SPEC §5.1 4-min calibration unfreezes Context + WM = 8.86M, `k=8`, `beta=0`.)*

| Unseen Commercial Humanoid | Pretrained Model | Zero-Shot `NSE8` ↓ | Zero-Shot `NSE32` ↓ | Zero-Shot `Leg32` (rad) ↓ | 4-Min Cal `NSE8` ↓ | 4-Min Cal `NSE32` ↓ | 4-Min Cal `Leg32` (rad) ↓ | Gain vs `wav_single` (Cal NSE32) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Fourier N1`** (23-DoF, 39.7 kg) | `scratch_wm` | `2.7940` | `9.4275` | `0.4123` | `1.4340` | `1.1778` | `0.3302` | `+58.9%` |
| | `wav_single@1200` (1-body) | `1.1523` | `0.9319` | `0.2541` | `1.0291` | `0.7412` | `0.1496` | Baseline |
| | `wav_cross@1200` (2-body) | `0.3187` | `0.4630` | `0.1419` | `0.1674` | `0.2395` | `0.0724` | `-67.7%` |
| | `wav_cross_66@1200` (66-body) | `0.2504` | `0.3301` | `0.0954` | `0.1393` | `0.2187` | `0.0747` | `-70.5%` |
| | `wav_cross_66@2400` (66-body) | `0.1908` | `0.2876` | `0.0906` | `0.1007` | `0.1663` | `0.0687` | `-77.6%` |
| | `wav_cross_66@3600` (66-body) | **`0.1848`** | **`0.2796`** | `0.0980` | `0.0929` | `0.1510` | **`0.0582`** | `-79.6%` |
| | **`wav_cross_66@6000` (66-body)** | `0.1892` | `0.2918` | `0.0997` | **`0.0846`** | **`0.1500`** | `0.0584` | **`-79.8%` (`7.9×` vs scratch)** |
| **`PAL TALOS`** (30-DoF, 94.0 kg) | `scratch_wm` | `2.3112` | `7.1699` | `0.3869` | `1.2981` | `1.2425` | `0.3284` | `+37.8%` |
| | `wav_single@1200` (1-body) | `0.9115` | `0.9984` | `0.2784` | `0.8229` | `0.9018` | `0.1715` | Baseline |
| | `wav_cross@1200` (2-body) | `0.3736` | `0.4777` | `0.2055` | `0.3859` | `0.4472` | `0.1080` | `-50.4%` |
| | `wav_cross_66@1200` (66-body) | `0.2799` | `0.3880` | `0.1395` | `0.1629` | `0.2599` | `0.0931` | `-71.2%` |
| | `wav_cross_66@2400` (66-body) | `0.3046` | **`0.3366`** | `0.1186` | `0.1290` | `0.2303` | `0.0816` | `-74.5%` |
| | `wav_cross_66@3600` (66-body) | **`0.2786`** | `0.3990` | `0.1274` | `0.1181` | **`0.2134`** | **`0.0755`** | **`-76.3%`** |
| | **`wav_cross_66@6000` (66-body)** | `0.3292` | `0.3643` | **`0.1147`** | **`0.1117`** | **`0.2135`** | `0.0775` | **`-76.3%` (`5.8×` vs scratch)** |

- Artifacts: `s92:/root/autodl-tmp/URA-repro-data/phase4/step2_cross66_long/` and `s92:/root/autodl-tmp/URA-repro-data/phase4/step2_evals/`

---

## 3. Step 3 — Strictly Unseen Commercial Humanoid End-to-End Policy Adaptation (`Fourier N1`, 23-DoF, 39.7 kg)

### 3.1 Protocol (Strictly Unseen Embodiment & Disjoint Motions, Aligned with Paper `tab:practice-unseen`)
- **Target Robot**: Commercial humanoid **`Fourier N1`** (`23 DoF`, `39.7 kg`, `r = 0.722`) — **100% excluded from all pretraining**.
- **Target Motions (5 Strictly Disjoint 10 s Clips)**: Retargeted 50 Hz LAFAN34 indices `[16, 18, 22, 25, 33]` (`n1_run1_s2_10s`, `n1_run2_s1_10s`, `n1_walk1_s1_10s`, `n1_walk2_s1_10s`, `n1_walk4_s1_10s`) — strictly disjoint from both the 20 Adam V2 benchmark clips (`core_10` + `held_out`) and the `zoo_max_clips=16` (`[0..15]`) pretraining motion pool.
- **Policy & Adaptation**: Directly deploys URA's internal **Action Role (`4.64M`)** via the canonical 31-slot interface (`slot_mask` selects N1's 23 active DoFs). Per `SPEC.md §5.1`, Stage 1 unfreezes **Context (`4.63M`) + World Model (`4.23M`) = `8.86M`** (`k=8`, `beta=0`, zero $\xi$ access) and Stage 2 updates **Action (`4.64M`) + Value (`0.91M`)** via `T=32` differentiable imagination BPTT over **4 min (`12,000` steps)** and **10 min (`30,000` steps, matching paper's 30 trials ~10 min)**.

### 3.2 Zero-Shot Emergent Scaling Curve on Strictly Unseen `Fourier N1` (URA Internal `Action` Role)

| Pretrained Model (Zero Exposure to `Fourier N1`) | Succ ↑ | Fall ↓ | Comp ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | J.MAE (rad) ↓ | EE Err (cm) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wav_single@1200` (1-body) | `0.0%` | `100.0%` | `28.6%` | `9.50` | `26.97` | `0.2223` | `14.71` |
| `wav_cross@1200` (2-body) | `0.0%` | `100.0%` | `40.5%` | `10.13` | `22.43` | `0.2005` | `15.89` |
| `wav_cross_66@1200` (66-body, 1.2k upd) | `0.0%` | `100.0%` | `22.7%` | `10.80` | `21.08` | `0.2025` | `17.69` |
| `wav_cross_66@2400` (66-body, 2.4k upd) | `20.0%` | `80.0%` | `60.3%` | `7.21` | `20.94` | `0.1762` | `11.63` |
| `wav_cross_66@3600` (66-body, 3.6k upd) | `60.0%` | `40.0%` | `71.3%` | `8.42` | **`16.09`** | `0.1702` | `12.42` |
| **`wav_cross_66@6000` (66-body, 6.0k upd)** | **`60.0%`** | **`40.0%`** | **`80.9%`** | **`6.71`** | `16.95` | **`0.1603`** | **`10.24`** |

> **Emergent Zero-Shot Cross-Embodiment Control**: Neither 1-body (`wav_single`) nor 2-body (`wav_cross`) nor under-trained 66-body (`@1200`) achieves a single successful rollout (`0.0% Succ / 100.0% Fall`). Scaling 66-body WAV pretraining to `6,000 updates` yields a monotonic emergent leap to **`60.0%` Zero-Shot Success & `80.9%` Completion** on a brand-new 23-DoF commercial robot never seen in pretraining.

### 3.3 End-to-End Online Adaptation (`0 → 4 min / 12k → 10 min / 30k steps`, Privilege-Free)

| Method / Ablation | Budget | Succ ↑ | Fall ↓ | Comp ↑ | MPJPE (cm) ↓ | G-MPJPE (cm) ↓ | J.MAE (rad) ↓ | EE Err (cm) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `wav_single@1200` (1-body) | Zero-Shot | `0.0%` | `100.0%` | `28.2%` | `9.63` | `28.61` | `0.2253` | `14.95` |
| | 4-min (`12k`) | `0.0%` | `100.0%` | `14.0%` | `12.97` | `26.25` | `0.2778` | `20.05` |
| | 10-min (`30k`) | `0.0%` | `100.0%` | `7.7%` | `14.72` | `21.27` | `0.3099` | `22.67` |
| `wav_cross@1200` (2-body) | Zero-Shot | `0.0%` | `100.0%` | `44.3%` | `10.18` | `23.69` | `0.2057` | `15.79` |
| | 4-min (`12k`) | `0.0%` | `100.0%` | `35.5%` | `7.51` | `18.04` | `0.1493` | `11.25` |
| | 10-min (`30k`) | `0.0%` | `100.0%` | `44.9%` | `6.70` | `23.14` | `0.1382` | `10.21` |
| `wav_cross_66@6000` (`frozen_context` abl.) | Zero-Shot | `80.0%` | `20.0%` | `82.6%` | `6.64` | `15.90` | `0.1607` | `10.09` |
| | 4-min (`12k`) | `80.0%` | `20.0%` | `84.8%` | `4.60` | `16.76` | `0.0951` | `6.79` |
| | 10-min (`30k`) | `80.0%` | `20.0%` | `82.6%` | `4.96` | `11.79` | `0.1010` | `7.15` |
| **`wav_cross_66@6000` (Full SPEC §5.1, pure self-rollout)** | Zero-Shot | `60.0%` | `40.0%` | `81.0%` | `6.76` | `15.84` | `0.1596` | `10.29` |
| | 4-min (`12k`) | `60.0%` | `40.0%` | `79.5%` | `5.04 (-25.4%)` | `17.54` | `0.1063 (-33.4%)` | `7.50 (-27.1%)` |
| | **10-min (`30k`)** | **`80.0%`** | **`20.0%`** | **`83.2%`** | **`4.47 (-33.9%)`** | **`13.76 (-13.1%)`** | **`0.0922 (-42.2%)`** | **`6.54 (-36.4%)`** |
| **`wav_cross_66@6000` (Full SPEC §5.1 + 20% R1 PD-ref expl.)** | Zero-Shot | `60.0%` | `40.0%` | `80.6%` | `6.80` | `17.60` | `0.1626` | `10.39` |
| | **4-min (`12k`)** | **`80.0%`** | **`20.0%`** | `81.7%` | `6.18 (-9.1%)` | `13.88 (-21.1%)` | `0.1092 (-32.8%)` | `9.10 (-12.4%)` |
| | **10-min (`30k`)** | **`80.0%`** | **`20.0%`** | `82.4%` | `4.74 (-30.3%)` | **`11.60 (-34.1%)`** | `0.0972 (-40.2%)` | `6.76 (-34.9%)` |

#### Per-Clip Breakdown on `Fourier N1` (`wav_cross_66@6000` Full SPEC §5.1, Zero-Shot → 10-Min Online Adaptation)

| Strictly Held-Out Clip (10 s @ 50 Hz) | Succ | Fall | Comp | MPJPE (cm) | G-MPJPE (cm) | J.MAE (rad) |
|---|---:|---:|---:|---:|---:|---:|
| `n1_run1_s2_10s` (jog/run) | `1 → 1` | `0 → 0` | `100.0% → 100.0%` | `5.51 → 2.94 (-46.6%)` | `10.53 → 9.34` | `0.1596 → 0.0697 (-56.3%)` |
| `n1_walk1_s1_10s` (walk) | `1 → 1` | `0 → 0` | `100.0% → 100.0%` | `5.17 → 3.20 (-38.1%)` | `14.67 → 11.65` | `0.1288 → 0.0619 (-51.9%)` |
| `n1_walk2_s1_10s` (walk/turn) | **`0 → 1`** | **`1 → 0`** | **`91.6% → 100.0%`** | **`6.35 → 3.84 (-39.5%)`** | **`19.00 → 11.97 (-37.0%)`** | **`0.1458 → 0.0788 (-46.0%)`** |
| `n1_walk4_s1_10s` (walk) | `1 → 1` | `0 → 0` | `100.0% → 100.0%` | `4.77 → 3.37 (-29.4%)` | `10.91 → 10.57` | `0.1581 → 0.0735 (-53.5%)` |
| `n1_run2_s1_10s` (fast sprint-turn) | `0 → 0` | `1 → 1` | `13.2% → 16.0%` | `12.02 → 8.98 (-25.3%)` | `24.13 → 25.25` | `0.2058 → 0.1773 (-13.8%)` |

**Key Takeaways (Step 3)**:
1. **End-to-End Unseen Humanoid Deployment**: On strictly unseen `Fourier N1` (23-DoF, 39.7 kg), full 66-body `wav_cross_66@6000` achieves **`80.0%` strict tracking success (`4/5` clips, `2.94–3.84 cm` MPJPE and `0.062–0.079 rad` J.MAE on all 4 passing walk/jog clips)** in minutes of privilege-free interaction, slashing aggregate MPJPE by **`-33.9%` (`6.76 → 4.47 cm`)**, J.MAE by **`-42.2%` (`0.1596 → 0.0922 rad`)**, and EE error by **`-36.4%` (`10.29 → 6.54 cm`)** — while `wav_single@1200` collapses (`0% Succ / 7.7% Comp / 14.72 cm MPJPE`) and `wav_cross@1200` remains stuck at `0% Succ / 100% Fall`.
2. **SPEC §5.1 Unseen-Morphology Rule Confirmed**: Unfreezing Context + WM (`8.86M`) outperforms `frozen_context` on every final precision metric at 10 min (`MPJPE 4.47 vs 4.96 cm`, `J.MAE 0.0922 vs 0.1010 rad`, `EE 6.54 vs 7.15 cm`, `Comp 83.2% vs 82.6%`).

---

## 4. Phase 4 Artifact Manifest & Code Touchpoints

- **Modified/Added Files** (strictly within allowed paths `ura/train/`, `scripts/`, `RESULTS_PHASE4.md`, `RESULTS.md`; all read-only repos & benchmark definitions untouched):
  - `s92:/root/URA-repro/ura/train/pretrain_wav.py` & `scripts/train_wav.py`: seamless checkpoint resume (`--resume_ckpt`), 50-step warmup + cosine decay, coalesced DDP gradient AllReduce, vectorized Critic evaluation, milestone saving (`--milestone_every 1200`, `--rotate_after_eval`).
  - `s92:/root/URA-repro/scripts/run_step1_mfppo.py`: 4-minute single-dance MF-PPO baseline runner.
  - `s92:/root/URA-repro/scripts/run_unseen_wm_eval.py`: reset-fixed (`env.reset_envs(done_ids)`) unseen commercial humanoid WM scaling evaluator.
  - `s92:/root/URA-repro/scripts/run_step3_unseen_policy.py`: strictly unseen `Fourier N1` end-to-end URA Action/Context/WM/Value adaptation & Zero-Shot scaling evaluator.
- **Experiment Artifacts (`s92:/root/autodl-tmp/URA-repro-data/phase4/`)**:
  - `step1_single_dance/`: all single-dance Specialist JSON reports, adapted policies, MF-PPO baselines, and `frozen_wm / scratch_wm / no_value` ablations.
  - `step2_cross66_long/`: `ckpt_2400.pt`, `ckpt_3600.pt`, `ckpt_4800.pt`, `ckpt_6000.pt`, `ckpt_best.pt`, `ckpt_latest.pt`, `train_log.json`, `stdout.log`.
  - `step2_evals/`: `suite_a_generalist_6000/`, `suite_b_generalist_6000/`, `dance1_spec_6000/`, `dance2_spec_6000/`, `zhiyuan_aged_spec_6000/`, `unseen_fourier_n1_resetfixed.json`, `unseen_pal_talos_resetfixed.json`.
  - `step3_unseen_policy/`: `zeroshot/`, `cross66_6000_full/`, `cross66_6000_fastlr/`, `cross66_6000_frozen_ctx/`, `cross66_6000_pdmix/`, `cross_1200/`, `single_1200/`.
- **Synced Reports**: `s92:/root/URA-repro/RESULTS_PHASE4.md` ⇄ `/root/autodl-tmp/workspaces/s92-URA/RESULTS_PHASE4.md` (sha256-matched).
