# URA Cross-Embodiment Humanoid Robot Zoo (`ura/zoo/`)

A verified **68-embodiment** cross-morphology humanoid library following the URA / URA-HO paradigm (60–72 embodiments):
- **23 Real Commercial Humanoids** across **12 real-world OEMs** (**21 training** + **2 strictly held-out unseen evaluation** humanoids: `fourier_n1` & `pal_talos`)
- **45 Procedural Morphological Variants** (all generated strictly from commercial **training** bases, zero held-out leakage)
- **66 Training Embodiments + 2 Held-Out Unseen Commercial Embodiments = 68 Total**

## Verification Summary (CPU-Only, `CUDA_VISIBLE_DEVICES=""`)

Command:
```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/root/URA-repro /root/PartyMimic/.venv/bin/python -m ura.zoo.verify_zoo
```

| Metric | Result |
|---|---|
| Total embodiments | **68** (23 commercial + 45 procedural) |
| Train / Held-Out Unseen Eval split | **66 train** / **2 held-out eval** (`fourier_n1`, `pal_talos`) |
| Active DoF span | **18 – 31 DoF** (18:1, 19:2, 20:6, 21:3, 22:10, 23:15, 24:3, 25:7, 26:2, 27:6, 28:2, 29:5, 30:1, 31:5) |
| Mass span | **3.15 – 100.00 kg** (procedural range: 10.00 – 100.00 kg) |
| Standing height span | **0.51 – 1.95 m** (procedural range: 0.69 – 1.95 m) |
| `MjModel` + `MjSpec` compile pass rate | **68 / 68 (100%)** |
| `mjlab.entity.Entity(build_mjlab_entity_cfg(rid))` compile pass rate | **68 / 68 (100%)** |
| `RobotMorphology` 722-D $\kappa_r$ finite & exact match (`adam_v2`, `unitree_g1` diff `< 1e-6`) | **68 / 68 (100%)** |
| `DifferentiableFK` vs MuJoCo `xpos/xquat` (16 random poses × 14 bodies) | **68 / 68 (100%)**, worst-case pos error **`4.65e-07 m`** (`< 1e-4 m`) |
| 50 Hz retargeted motion + 100-step MuJoCo PD tracking on flat ground | **68 / 68 (100%)**, zero NaNs / zero explosions |
| Full verification wall time | **20.07 s** (pure CPU, 0 GPU memory used) |

Full structured report: `/root/autodl-tmp/URA-repro-data/robot_zoo/verify_report.json`

---

## Real Commercial Humanoids (23 Total: 21 Train + 2 Held-Out Unseen Eval)

All commercial models except `adam_v2` and `unitree_g1` (which keep their exact original MJCFs & nominal specs from `ura/morphology.py` for bit-identical compatibility) are canonicalized into self-contained XMLs under `/root/autodl-tmp/URA-repro-data/robot_zoo/commercial/<robot_id>/<robot_id>.xml`:
- Embedded ground planes stripped (compatible with `mjlab` flat terrain)
- Non-31-slot finger/gripper/dummy joints removed (single hinge per body, 1 freejoint root)
- World-frame joint axes aligned to canonical URA signs (`+X` roll, `+Y` pitch, `+Z` yaw) with matching swapped/negated joint limits
- Missing collision geometries patched (e.g., `apptronik_apollo` primitive foot/body collision boxes)
- Physically scaled `kp / kd / armature / torque / vel` via $m g h$ & Froude scaling with explicit PD stability floor

| # | `robot_id` | OEM | Model | Split | DoF | Mass (kg) | Height (m) | Axis Flips | Max FK Err (m) | 100-Step PD |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `adam_v2` | PNDbotics | Adam V2 (25-DoF) | `train` | 25 | 58.75 | 1.65 | 0 | `2.93e-07` | PASS (qd=8.6) |
| 2 | `unitree_g1` | Unitree Robotics | G1 (29-DoF) | `train` | 29 | 33.34 | 1.27 | 0 | `3.36e-07` | PASS (qd=14.8) |
| 3 | `pndbotics_adam_sp` | PNDbotics | Adam SP (29-DoF) | `train` | 29 | 62.10 | 1.68 | 0 | `3.53e-07` | PASS (qd=4.4) |
| 4 | `pndbotics_adam_lite` | PNDbotics | Adam Lite (25-DoF) | `train` | 25 | 58.19 | 1.65 | 0 | `3.01e-07` | PASS (qd=4.4) |
| 5 | `engineai_pm01` | EngineAI | PM01 (24-DoF) | `train` | 24 | 41.00 | 1.38 | 0 | `2.91e-07` | PASS (qd=7.9) |
| 6 | `engineai_t800` | EngineAI | T800 (25-DoF) | `train` | 25 | 84.92 | 1.78 | 0 | `3.11e-07` | PASS (qd=10.7) |
| 7 | `unitree_h1` | Unitree Robotics | H1 (19-DoF) | `train` | 19 | 51.44 | 1.80 | 0 | `2.74e-07` | PASS (qd=9.6) |
| 8 | `unitree_h1_2` | Unitree Robotics | H1-2 (27-DoF) | `train` | 27 | 66.98 | 1.78 | 0 | `2.91e-07` | PASS (qd=12.6) |
| 9 | `unitree_h2` | Unitree Robotics | H2 (31-DoF) | `train` | 31 | 71.29 | 1.80 | 0 | `2.77e-07` | PASS (qd=23.0) |
| 10 | `unitree_r1` | Unitree Robotics | R1 (24-DoF) | `train` | 24 | 28.93 | 1.21 | 0 | `2.97e-07` | PASS (qd=16.1) |
| 11 | `booster_t1` | Booster Robotics | T1 (23-DoF) | `train` | 23 | 31.61 | 1.18 | 0 | `3.06e-07` | PASS (qd=9.1) |
| 12 | `booster_t1_27dof` | Booster Robotics | T1 Wrists (27-DoF) | `train` | 27 | 34.51 | 1.18 | 0 | `2.53e-07` | PASS (qd=19.9) |
| 13 | `booster_k1` | Booster Robotics | K1 (22-DoF) | `train` | 22 | 18.71 | 0.95 | 0 | `2.05e-07` | PASS (qd=7.7) |
| 14 | `apptronik_apollo` | Apptronik | Apollo (31-DoF) | `train` | 31 | 80.90 | 1.73 | 1 | `3.38e-07` | PASS (qd=42.9) |
| 15 | `robotis_op3` | ROBOTIS | OP3 (20-DoF) | `train` | 20 | 3.15 | 0.51 | 11 | `2.23e-07` | PASS (qd=2.0) |
| 16 | `berkeley_humanoid_lite` | UC Berkeley | Berkeley Humanoid Lite (22-DoF) | `train` | 22 | 16.33 | 0.88 | 8 | `3.69e-07` | PASS (qd=9.8) |
| 17 | `fourier_gr3` | Fourier Intelligence | GR-3 v2.1.1 (31-DoF) | `train` | 31 | 70.63 | 1.65 | 0 | `4.22e-07` | PASS (qd=5.0) |
| 18 | `hightorque_hi` | HighTorque | Hi (25-DoF) | `train` | 25 | 17.77 | 0.95 | 0 | `2.28e-07` | PASS (qd=10.5) |
| 19 | `kuavo_s45` | Leju Robotics | Kuavo S45 (28-DoF) | `train` | 28 | 51.71 | 1.66 | 0 | `3.25e-07` | PASS (qd=6.0) |
| 20 | `openloong` | OpenLoong | AzureLoong (31-DoF) | `train` | 31 | 77.35 | 1.82 | 10 | `3.44e-07` | PASS (qd=5.1) |
| 21 | `tienkung` | X-Humanoid | TienKung (20-DoF) | `train` | 20 | 61.76 | 1.63 | 0 | `3.35e-07` | PASS (qd=9.2) |
| **22** | **`fourier_n1`** | **Fourier Intelligence** | **N1 (23-DoF) [HELD-OUT]** | **`heldout_eval`** | **23** | **39.73** | **1.30** | **2** | **`2.56e-07`** | **PASS (qd=11.6)** |
| **23** | **`pal_talos`** | **PAL Robotics** | **TALOS (30-DoF) [HELD-OUT]** | **`heldout_eval`** | **30** | **94.00** | **1.75** | **0** | **`3.08e-07`** | **PASS (qd=18.4)** |

---

## Procedural Morphological Family (45 Training Variants)

Generated deterministically (`seed=2026`) by `ura/zoo/procedural_morph.py` into `/root/autodl-tmp/URA-repro-data/robot_zoo/procedural/morph_01_* .. morph_45_*` across all 20 full/mid-size commercial training bases (`2–3` variants per base; zero variants from held-out `fourier_n1` or `pal_talos`):
- **Height tiers**: stratified across `0.69 m – 1.95 m`
- **Mass range**: `10.00 kg – 100.00 kg` with rigid-body inertia scaling $I \propto m L^2$
- **Bilateral proportion perturbations**: `s_leg ∈ [0.88, 1.13]`, `s_arm ∈ [0.86, 1.14]`, `s_torso ∈ [0.90, 1.12]`, `s_width ∈ [0.88, 1.14]`
- **Topological DoF lock profiles**: `full` (4), `no_head` (5), `waist1` (8), `no_waist` (9), `wrist1` (4), `no_wrist` (4), `no_ank_roll` (2), `compact_arms` (9) — preserving all 14 tracked bodies as fixed links when locked
- **Physical actuator scaling**: $k_p, \tau \propto m g h$, $k_d \propto m g h \sqrt{h/g}$, $a \propto m h^2$, $v_{\max} \propto \sqrt{g/h}$, plus per-variant spec multipliers

---

## Quick Integration API for `ura-core`

```python
from ura.zoo import (
    list_train_robots,                 # () -> tuple of 66 train robot_ids
    list_eval_robots,                  # () -> ("fourier_n1", "pal_talos")
    get_robot_entry,                   # (robot_id) -> ZooRobotEntry (mjcf_path, stand_root_z, nominal_specs, ...)
    build_zoo_morphology,              # (robot_id, device, spec_scales=None, log_normal_noise_std=0.0) -> RobotMorphology (722-D kappa)
    sample_randomized_zoo_morphology,  # (robot_id, device, log_normal_noise_std=0.05, rng=None) -> (RobotMorphology, scales)
    build_zoo_fk,                      # (robot_id, device) -> DifferentiableFK (<5e-7 m error)
    build_mjlab_entity_cfg,            # (robot_id) -> mjlab.entity.EntityCfg ready for Scene/Simulation (68/68 verified!)
    retarget_clip_to_robot,            # (root_pos, root_quat, q_slot, target_robot_id, src_robot_id) -> RetargetedClip
    load_and_retarget_lafan34,         # (target_robot_id, max_clips=None, device="cpu") -> RetargetedClip (50 Hz LAFAN34)
    load_and_retarget_adam_clips,      # (target_robot_id, max_clips=32, exclude_eval=True, device="cpu") -> RetargetedClip (50 Hz Adam)
)
```

### Dropping Any Zoo Robot into `mjlab` / `mujoco_warp` (Example)

```python
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from ura.zoo import build_mjlab_entity_cfg, build_zoo_fk, sample_randomized_zoo_morphology, load_and_retarget_lafan34

rid = "unitree_h2"  # or any of the 66 list_train_robots() / 2 list_eval_robots()
morph, scales = sample_randomized_zoo_morphology(rid, device="cuda:0")
fk = build_zoo_fk(rid, device="cuda:0")
clip = load_and_retarget_lafan34(rid, max_clips=34, device="cuda:0")

scene_cfg = SceneCfg(
    num_envs=256,
    env_spacing=0.0,
    terrain=TerrainEntityCfg(terrain_type="plane"),
    entities={"robot": build_mjlab_entity_cfg(rid)},
)
```

---

## File Layout

- Code (`s92:/root/URA-repro/ura/zoo/`):
  - `__init__.py` — public exports
  - `harvest_commercial.py` — commercial MJCF harvester & canonicalizer (23 robots)
  - `procedural_morph.py` — procedural morphological generator (45 variants)
  - `registry.py` — unified registry, 722-D `build_zoo_morphology`, `build_zoo_fk`, `build_mjlab_entity_cfg`
  - `retarget.py` — 50 Hz 31-slot cross-embodiment motion retargeter (LAFAN34 & Adam V2 train clips)
  - `verify_zoo.py` — parallel CPU verification suite
- Assets & Manifests (`s92:/root/autodl-tmp/URA-repro-data/robot_zoo/`):
  - `sources/` — sparse clones of `mujoco_menagerie`, `unitree_mujoco`, `YanjieZe/GMR`
  - `commercial/` — canonicalized XMLs + `commercial_manifest.json`
  - `procedural/` — 45 procedural variant XMLs + `procedural_manifest.json`
  - `verify_report.json` — full 68-robot CPU verification log
