# URA: Universal Real-World Adaptation for Humanoid Motion Tracking

An unofficial PyTorch + MuJoCo-Warp reproduction, 68-embodiment scaling study, and solver/runtime optimization (`ura-v8`) of **AstraBrain URA** (*Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes*, `arXiv:2612.29055`).

> **Scope & Status**
> - **Algorithmic Reproduction (Phases 1–5)**: Strictly privilege-free 14.41M-parameter WAV MoT Transformer, 68-robot cross-embodiment library (66 training + 2 strictly held-out commercial humanoids), 6-GPU DDP pretraining scaled to `30,000` updates, and minute-scale (`<= 12,000` steps @ 50 Hz = 4.0 min) black-box hardware-mismatch adaptation.
> - **Runtime Acceleration (`ura-v8`)**: End-to-end 4-minute Adam V2 adaptation accelerated **20.96×** (`678.345 s -> 32.360 s` median across 18 seeds on RTX 4090) via specialized small-batch Warp/CUDA physics kernels, CUDA Graph capture, and model-side packing/fusion.
> - **Independent Verification**: `33 / 33` automated audit checks passed across Phases 1–4 ([VERIFY_REPORT.md](VERIFY_REPORT.md)), plus 18-seed four-arm timing/tracking confirmation and 504-run frozen-policy ABBA/BAAB crossover evaluation for `ura-v8` ([OPTIMIZATION_V8.md](OPTIMIZATION_V8.md)).

---

## Key Features

- **14.41M WAV MoT Transformer** ([ura/model/wav_transformer.py](ura/model/wav_transformer.py)):
  - **Context Role (4.63M)**: 722-D dimensionless morphology encoder + 50-step history encoder (`H_old` + `H_recent`).
  - **World-Model Role (4.23M)**: `k=8` open-loop autoregressive dynamics model over canonical 31-DoF slots (`bf16` attention/MLP with `fp32` state integration and differentiable FK).
  - **Action Role (4.64M)** & **Privilege-Free Value MLP (0.91M)**: `T=32` differentiable imagination BPTT with TD(λ=0.95) bootstrapping and optional TD3+BC anti-forgetting anchor.
  - **Strict Privilege-Free Enforcement**: Pretraining-only `AuxSysIDDecoder` (0.068M) is never called during target adaptation or deployment (`beta=0`); target interaction goes strictly through `BlackBoxTargetEnv` ([ura/bench/mismatch_env.py](ura/bench/mismatch_env.py)).
- **68-Embodiment Humanoid Robot Zoo** ([ura/zoo/](ura/zoo/), [ROBOT_ZOO.md](ROBOT_ZOO.md)):
  - **23 real commercial humanoids** across 12 OEMs (`21` train + `2` strictly held-out unseen evaluation robots: `fourier_n1` 23-DoF / 39.7 kg and `pal_talos` 30-DoF / 94.0 kg) + **45 procedural morphological variants** (`18–31 DoF`, `3.15–100 kg`, `0.51–1.95 m`).
  - 68/68 compile cleanly in MuJoCo & `mjlab`, with `DifferentiableFK` matching MuJoCo `xpos/xquat` within `4.65e-7 m` worst-case error.
- **External Policy Bridge** ([ura/model/external_policy_bridge.py](ura/model/external_policy_bridge.py)):
  - Read-only differentiable wrapper for a pretrained 250k Adam V2 whole-body tracker (`PartyMimic`), freezing `enc`/`obs_norm`/`goal_norm` and adapting `dec` (4.61M) through the calibrated world model.
- **Small-Batch Physics & Runtime Acceleration (`ura-v8`)** ([ura/bench/_small_step.py](ura/bench/_small_step.py), [ura/bench/_descent.py](ura/bench/_descent.py), [ura/bench/_contact.py](ura/bench/_contact.py), [ura/bench/_body_tree.py](ura/bench/_body_tree.py)):
  - Warp-level 31-D Cholesky solver, fused mass/Jacobian/gradient/Hessian Newton updates, CUDA Graph replay, and packed query/calibration projections, with clean per-feature fallback flags.

---

## Headline Results

### 1. Cross-Embodiment Pretraining Scaling (`1.2k -> 6k -> 20k -> 30k` Updates, 6× RTX 4090 DDP)

Evaluated on strictly unseen commercial humanoids (`Fourier N1` and `PAL TALOS`, zero pretraining exposure) using reset-fixed 4-minute target buffers (`scripts/run_unseen_wm_eval.py`, `seed=42`) and 5 disjoint 10 s LAFAN locomotion clips (`scripts/run_step3_unseen_policy.py`):

| Unseen Commercial Humanoid | Pretrained Model | 4-Min Cal `NSE_8` ↓ | 4-Min Cal `NSE_32` ↓ | Zero-Shot Policy Succ / Comp | Online Adapted Policy Succ / Comp / MPJPE |
|---|---|---:|---:|---|---|
| **Fourier N1** (23-DoF, 39.7 kg) | `wav_single@1.2k` (1-body) | 1.0291 | 0.7412 | 0% / 28.6% | 0% / 7.7% / 14.72 cm (10m) |
| | `wav_cross@1.2k` (2-body) | 0.1674 | 0.2395 | 0% / 40.5% | 0% / 44.9% / 6.70 cm (10m) |
| | `wav_cross_66@6k` (66-body) | 0.0684 | 0.1331 | 60% / 81.0% | 80% / 83.2% / 4.47 cm (10m) |
| | `wav_cross_66@30k` (66-body) | **0.0475** | **0.1149** | **80% / 84.0%** | **80% / 82.8% / 4.59 cm** (`G-MPJPE 11.00 cm`, 10m `full`) |
| **PAL TALOS** (30-DoF, 94.0 kg) | `wav_single@1.2k` (1-body) | 0.8229 | 0.9018 | — | — |
| | `wav_cross_66@6k` (66-body) | 0.1370 | 0.1907 | 40% / 59.9% | 40% / 60.8% / 8.17 cm (10m) |
| | `wav_cross_66@24k` (66-body) | 0.1207 | 0.1815 | 60% / 68.7% | **80% / 83.6% / 6.15 cm** (10m) |
| | `wav_cross_66@30k` (66-body) | **0.1153** | 0.1829 | **80% / 83.2%** | **80% / 83.8% / 6.50 cm** (4m)* |

*\*At `30k`, `PAL TALOS` reaches `80% Succ / 6.50 cm MPJPE` in 4 minutes, but running 6 additional rounds at constant `lr_actor=4.8e-5` without decay over-steps (`40%` at 10 min). Full tables in [RESULTS_PHASE4.md](RESULTS_PHASE4.md) and [RESULTS_1A_SCALE30K.md](RESULTS_1A_SCALE30K.md).*

### 2. 4-Minute Black-Box Hardware-Mismatch Adaptation on Adam V2

Adapting the frozen-encoder 250k `PartyMimic` policy under **worn-joint mismatch** (`suite_a_worn`: 3× hip/knee damping, 2.5× leg friction) and **extreme 6-factor aging** (`suite_b_aged`: + 0.72× torque/Kp/Kd, 20 ms lag, ±0.02 rad backlash, +6 kg torso payload):

| Benchmark (`<= 12,000` steps, `seed=42`) | Zero-Shot (250k) | 4-Min MF-PPO | URA (`wav_cross_66@6k`) | URA (`wav_cross_66@30k`) |
|---|---|---|---|---|
| `suite_a_worn` · `dance1_subj2_peak20s` (Specialist) | Fall 0%, G-MPJPE `143.56 cm` | Fall 100%, Comp `7.5%` | Fall 0%, G-MPJPE **`32.26 cm`** (`-77.5%`) | Fall 0%, G-MPJPE `41.22 cm` (`-71.3%`) |
| `suite_a_worn` · `dance2_subj2_peak20s` (Specialist) | Fall 100%, Comp `39.9%` | Fall 100%, Comp `6.1%` | Fall 0%, Comp `100%`, MPJPE **`3.13 cm`** | Fall 0%, Comp `100%`, MPJPE `4.14 cm` |
| `suite_b_aged` · `nas_zhiyuan_003` (Specialist) | Fall 100%, Comp `12.6%` | Fall 100%, Comp `10.7%` | **Succ 100%**, MPJPE **`4.20 cm`** | Fall 0%, Comp `100%`, MPJPE `5.61 cm` |
| `suite_a_worn` · 20-Motion Generalist (`hard_dance` / `agile` / `held_out`) | Fall 20% / 40% / 0% | Fall 0% / 60% / 0% | **0% Fall / 100% Comp** on all 20 clips | **0% Fall / 100% Comp** (`hard_dance` G-MPJPE `64.3 cm`, `held_out` G-MPJPE `91.2 cm`) |
| `suite_b_aged` · 20-Motion Generalist (`held_out` 10 unseen clips) | Fall 100%, Comp `29.6%` | Fall 100%, Comp `26.8%` | Fall 10%, Comp `90.9%`, MPJPE **`5.59 cm`** | **Fall 0%, Comp 100%**, MPJPE `6.94 cm` |

- **Ablations Confirmed**: Removing pretraining (`scratch_wm`), Stage 1 WM calibration (`frozen_wm`), or Stage 2 value bootstrapping (`no_value`) degrades or collapses performance across both suites ([RESULTS.md](RESULTS.md), [RESULTS_PHASE4.md](RESULTS_PHASE4.md)).
- **Single-Seed Caveat**: The Phase 1–5 tables above use `seed=42`. Multi-seed closed-loop adaptation exhibits substantial variance (see `v8` 18-seed audit below), and `30k` improves unseen-robot transfer and `suite_b` survival while trading off some `suite_a` `held_out` global drift relative to `6k`.

### 3. `ura-v8` 20.96× Acceleration & 18-Seed Confirmation Audit

Measured on `s92` (6× RTX 4090, 1 GPU per job, seeds `42..59`, Adam V2 250k + 66-body 30k WAV, `suite_a_worn` `dance1_subj2_peak20s`, 6 rounds × 2,000 steps = 12,000 steps):

| Implementation (4-Arm Same-Host Confirmation, 18 Seeds) | Median Wall Time (`total_wall_s`) | Speedup vs Original | G-MPJPE Mean / Median (cm) | Local MPJPE Median (cm) | No-Fall Completion | Strict Success |
|---|---:|---:|---:|---:|---:|---:|
| Original (`ura-original`) | 678.345 s | 1.00× | 46.03 / 45.28 | 4.744 | 18/18 | 0/18 |
| `ura-v7` | 41.180 s | 16.47× | 40.07 / 37.32 | 4.591 | 18/18 | 2/18 |
| `ura-v8` (`URA_SMALL_STEP=0`, stock physics) | 38.765 s | 17.50× | 47.80 / 49.21 | 4.673 | 18/18 | 1/18 |
| **`ura-v8` (default)** | **32.360 s** | **20.96×** `[20.08, 21.34]` | **37.63 / 36.94** | 4.719 | 18/18 | 0/18 |

**Important Numerical & Performance Caveats** (full analysis in [OPTIMIZATION_V8.md](OPTIMIZATION_V8.md) and [verification/report_v8.html](verification/report_v8.html)):
- **No Claim of Bit-Exact / Lossless Closed-Loop Equivalence**: Under natural GPU concurrency, FP32 atomic accumulation order introduces tiny per-substep perturbations that closed-loop RL can amplify. In Round 1 paired runs, `v8` had `+11.14 cm` higher mean G-MPJPE than the archived original (`55.50` vs `44.37 cm`), whereas the balanced 4-arm confirmation reversed the sign to `-8.40 cm` (`37.63` vs `46.03 cm`). Fixing the secondary state-change accumulation order eliminates solver divergence (`0 / 24,000` single-world solves differ). Evaluating all 126 saved checkpoints under both physics paths in ABBA/BAAB order (504 runs) yields a signed difference of only `+0.06 cm` (95% CI `[-0.34, +0.45] cm`).
- **Remaining Bottleneck**: Total physics stepping is down to **5.389 s** (Newton solve **3.148 s**). The largest remaining stage is **policy & value differentiable imagination updates at 13.070 s** (37,450 kernels per captured graph, 28,586 below 2 µs). Further speedups toward 100× (`<= 6.78 s`) must target operator fusion in imagination/policy updates rather than physics micro-tuning.
- **Validated Activation Scope**: The specialized `ura-v8` Warp/CUDA physics path activates **only** for Adam V2 with `num_envs ∈ {1, 2}` (28 bodies, 31 generalized velocities, 25 actuators, 384 constraint rows, pyramidal cone, `implicitfast`, warm-started Newton). All other configurations fall back automatically.

---

## Repository Structure

```text
.
├── ura/
│   ├── paths.py                    # Centralized URA_* external asset/output path config & CLI
│   ├── interfaces.py               # Canonical 31-DoF slot contract & state delta/integration
│   ├── morphology.py               # 722-D dimensionless morphology descriptor (kappa_r)
│   ├── fk.py                       # Differentiable forward kinematics (< 5e-7 m vs MuJoCo)
│   ├── actuators.py                # 4-quadrant torque-speed envelope & actuator models
│   ├── graph.py                    # CUDA Graph forward/backward replay wrappers
│   ├── model/
│   │   ├── wav_transformer.py      # 14.41M WAV MoT Transformer (Context / WM / Action / Value)
│   │   ├── imagination.py          # T=32 differentiable BPTT imagination & TD(lambda) critic
│   │   ├── rollout.py              # k-step open-loop rollout & prediction losses/metrics
│   │   ├── rewards.py              # Differentiable tracking & smoothness reward terms
│   │   ├── external_policy_bridge.py # Read-only differentiable PartyMimic policy bridge
│   │   └── _bf16.py, _heads.py     # Packed projections & fused attention/head helpers
│   ├── train/
│   │   ├── pretrain_wav.py         # 6-GPU DDP WAV pretraining loop (resume, cosine LR, NaN guard)
│   │   └── pretrain_envs.py        # Multi-embodiment MuJoCo-Warp pretraining environments
│   ├── adapt/
│   │   ├── ura_adapt.py            # Minute-scale two-stage privilege-free adaptation engine
│   │   └── collection.py           # Target rollout & episode history collection
│   ├── bench/
│   │   ├── mismatch_env.py         # BlackBoxTargetEnv & hardware mismatch suites (worn / aged)
│   │   ├── _small_step.py, _descent.py, _contact.py, _body_tree.py, _drive.py, _spatial.py
│   │   │                           # Specialized v8 small-world Warp/CUDA physics solver
│   │   ├── baselines.py            # Zero-Shot & 4-min Model-Free PPO baselines
│   │   ├── clips.py, collector.py, evaluation.py, metrics.py, _gae.py
│   └── zoo/                        # 68-embodiment commercial + procedural robot zoo & retargeting
├── scripts/
│   ├── train_wav.py                # 1-GPU / 6-GPU DDP pretraining CLI
│   ├── run_ura_adapt.py            # 4-min URA adaptation & ablation CLI
│   ├── run_baselines.py            # Zero-Shot & MF-PPO multi-suite runner
│   ├── run_step1_mfppo.py          # Single-dance MF-PPO specialist baseline
│   ├── run_unseen_wm_eval.py       # Reset-fixed unseen commercial humanoid WM calibration
│   ├── run_step3_unseen_policy.py  # Unseen commercial humanoid end-to-end policy adaptation
│   └── render_videos.py            # Comparison rollout video renderer
├── tests/                          # Unit tests + independent Audits 1–6 & CPU Zoo audit
├── verification/                   # v6/v7/v8 timing, solver, crossover, and trace verification
│   └── results/                    # Archived verification summaries, logs, and proofs
├── .github/workflows/ci.yml        # Automated CPU verification & unit test CI
├── pyproject.toml                  # PEP 621 package metadata, optional extras & CLI entry points
├── requirements.txt                # Core Python dependencies
├── .env.example                    # Environment variable template for cross-host deployment
├── Makefile                        # Common install, path check, test, and verification targets
├── LICENSE                         # MIT License
└── *.md                            # Technical spec, audit, results, and optimization reports
```

---

## Environment & External Asset Requirements

Tested software stack (RTX 4090 / SM 8.9):
- **Python**: `3.13` (packaging & CPU verification scripts support Python `3.10+`)
- **PyTorch**: `2.9.0+cu128`
- **Physics / Simulation**: `mujoco 3.11.0`, `mujoco_warp 3.11.0`, `warp 1.16.0`, `mjlab >= 1.6.0`
- **Numerics**: `numpy`, `scipy`, `triton`

### Installation & Path Configuration

```bash
# Editable install (core dependencies; add `.[dev]` for pytest/hypothesis/ruff, `.[sim]` for GPU physics stack)
pip install -e . --no-build-isolation

# Inspect resolved external asset paths on the current machine
python3 -m ura.paths
# or after install:
ura-paths
```

> **External Dependencies Note**: This repository contains source code, tests, and verification logs only—it does **not** redistribute pretrained checkpoints, motion capture clips, or third-party robot XML assets. All external asset paths are centralized in [ura/paths.py](ura/paths.py) (defaulting to the original `s92` workspace layout for backward compatibility) and can be overridden on any host via `URA_*` environment variables (see [.env.example](.env.example)).

---

## Usage

### 1. Offline Verification (No GPU Required)

Recompute the `v8` statistical tables, interactive HTML report, path/packaging tests, and diagnostic unit tests on any CPU machine with Python `3.10+`:

```bash
make check
# Equivalent explicit commands:
python3 -m compileall -q ura scripts tests
CUDA_VISIBLE_DEVICES="" python3 -m pytest tests/test_paths.py
python3 -B verification/summarize_v8.py | cmp - verification/results/v8/summary.json
python3 -B verification/report_v8.py | cmp - verification/report_v8.html
python3 -B verification/test_trace.py
bash verification/test_idle_device.sh
```

> To verify the frozen `ura-v8` source checksum manifest (`verification/v8-runtime.sha256`), check out the `ura-v8` tag first: `git checkout ura-v8 && sha256sum -c --quiet verification/v8-runtime.sha256`.

### 2. Multi-Embodiment WAV Pretraining (6-GPU DDP)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 PYTHONPATH=.:/path/to/PartyMimic/src \
  torchrun --standalone --nproc_per_node=6 scripts/train_wav.py \
  --mode cross66 --total_updates 6000 \
  --num_envs_adam 512 --num_envs_zoo 256 \
  --wm_batch_size 256 --imag_batch_size 128 \
  --resample_spec_every 100 --rotate_after_eval --seed 42 \
  --save_dir /path/to/out/wav_cross_66
```

### 3. 4-Minute Black-Box Hardware-Mismatch Adaptation

Single-dance specialist (`dance1_subj2_peak20s` under `suite_a_worn`, exact 12,000 target steps):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:/path/to/PartyMimic/src \
  python3 scripts/run_ura_adapt.py \
  --mode ura_cross_66 \
  --wav_ckpt /path/to/ckpt_30000.pt \
  --suite suite_a_worn \
  --specialist_dance dance1_subj2_peak20s \
  --budget_min 4.0 --num_rounds 6 --collect_num_envs 2 \
  --wm_steps_per_round 25 --policy_steps_per_round 30 \
  --lr_actor 1e-5 --alpha_bc 1.0 --sigma_pos 0.15 --sigma_rot 0.20 \
  --seed 42 --save_dir /path/to/out/dance1_spec
```

### 4. Unseen Commercial Humanoid Evaluation (`Fourier N1` / `PAL TALOS`)

```bash
# Reset-fixed 4-minute WM calibration scaling
python3 scripts/run_unseen_wm_eval.py \
  --robot_id fourier_n1 \
  --models_json '{"cross66_30k": "/path/to/ckpt_30000.pt"}' \
  --out_path /path/to/out/unseen_n1.json

# End-to-end 0 -> 4 min -> 10 min policy adaptation on unseen Fourier N1
python3 scripts/run_step3_unseen_policy.py \
  --wav_ckpt /path/to/ckpt_30000.pt \
  --save_dir /path/to/out/n1_adapt
```

### 5. Runtime Feature & Fallback Flags (`ura-v8`)

Every `v8` runtime optimization can be toggled independently via environment variables:

| Environment Variable | Default | Effect when set to `0` |
|---|---|---|
| `URA_SMALL_STEP` | `1` | Disable specialized Adam V2 small-world Warp/CUDA physics path and revert to stock MuJoCo-Warp (also restores private `qLD`, `qLDiagInv`, `qacc_smooth` scratch outputs). |
| `URA_SKIP_UNUSED_SENSORS` | `1` | Restore full sensor updates inside the control loop. |
| `URA_OVERLAP_SETUP` | `1` | Disable overlapping native kernel compilation with CPU dependency imports. |
| `URA_JOIN_HEADS` | `1` | Disable fused QKV/rotary head projection layout. |
| `URA_PACK_CALIBRATION` | `1` | Disable weight packing during frozen-parameter calibration windows. |
| `URA_PACK_QUERY` | `1` | Disable shared state/action query packing. |

### 6. Independent Audits & Tests

```bash
# Audits 1–5 (privilege leakage, WAV math, FK/bridge, metrics/mismatch, experiments)
CUDA_VISIBLE_DEVICES=0 python3 tests/run_all_audits.py --stage all

# 68-robot CPU-only Zoo audit
CUDA_VISIBLE_DEVICES="" python3 tests/audit_zoo_cpu.py

# Phase 4 verification audit
CUDA_VISIBLE_DEVICES=0 python3 tests/audit_6_phase4.py
```

---

## Known Limitations

1. **Simulation-Only Mismatch**: All hardware degradation (`suite_a_worn`, `suite_b_aged`) and unseen-robot evaluations are validated in MuJoCo-Warp simulation; real-hardware deployment has not been tested.
2. **External Asset Provisioning**: While all external paths are now configurable via `URA_*` environment variables ([ura/paths.py](ura/paths.py), [.env.example](.env.example)), running GPU training or adaptation still requires supplying the external `PartyMimic` tracker, motion clips, and robot XMLs separately.
3. **Single-Seed Pretraining/Scaling vs. Multi-Seed Adaptation Variance**: Phases 1–5 scaling comparisons use `seed=42`, whereas the `v8` 18-seed study shows non-trivial closed-loop trajectory variance across seeds; strict tracking success (`<= 0.5r` max global deviation across all frames/bodies) remains `0/18` on `dance1_subj2_peak20s` even when all `18/18` complete without falling.
4. **Specialized Physics Solver Boundary**: The `ura-v8` physics speedup is verified only for Adam V2 at `num_envs ∈ {1, 2}` and relies on `mujoco_warp 3.11.0` / `warp 1.16.0` internals; generalizing to larger batch sizes or other robots requires re-validating tiling and register layouts.
5. **Archived Logs in Git Tree**: `verification/results/` stores ~28 MB of structured verification JSONs/logs directly in the repository for offline audit reproducibility.

---

## Documentation Index

| Document | Contents |
|---|---|
| [SPEC.md](SPEC.md) | Full URA (`arXiv:2612.29055`) mathematical & engineering specification |
| [ROBOT_ZOO.md](ROBOT_ZOO.md) | 68-embodiment humanoid library inventory & CPU verification summary |
| [RESULTS.md](RESULTS.md) | Phases 1–3: equal-compute 1/2/66-body pretraining, ablations, & Jacobian audit |
| [RESULTS_PHASE4.md](RESULTS_PHASE4.md) | Phase 4: single-dance specialists, `6k` scaling, & unseen `Fourier N1` policy adaptation |
| [RESULTS_1A_SCALE30K.md](RESULTS_1A_SCALE30K.md) | Phase 5: `6k -> 20k -> 30k` DDP scaling & `Fourier N1` / `PAL TALOS` results |
| [VERIFY_REPORT.md](VERIFY_REPORT.md) | Independent third-party verification report (`33 / 33` checks passed) |
| [OPTIMIZATION.md](OPTIMIZATION.md), [OPTIMIZATION_V7.md](OPTIMIZATION_V7.md), [OPTIMIZATION_V8.md](OPTIMIZATION_V8.md) | Progressive runtime acceleration reports (`v6` 7.67× -> `v7` 16.44× -> `v8` 20.96×) |
| [verification/V8.md](verification/V8.md), [verification/report_v8.html](verification/report_v8.html) | `v8` reproduction guide and interactive comparison report |
| [BENCH_BASELINE.md](BENCH_BASELINE.md), [ENV_AUDIT.md](ENV_AUDIT.md) | Baseline benchmark setup and `s92` hardware/software environment audit |

---

## Reference

This repository is an independent research reproduction and optimization of:

- **AstraBrain URA**: *Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes* (`arXiv:2612.29055`, [project page](https://ura-humanoid.github.io/)).
