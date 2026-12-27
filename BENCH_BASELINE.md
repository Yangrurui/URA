# URA 硬件失配“准真机”评测基准与基线实验报告 (`BENCH_BASELINE.md`)

> **生成时间**：2026-12-25  
> **负责角色**：`bench-env`（GPU 0–1 独占运行，零越权修改 `ura/model/`, `ura/train/`, `ura/adapt/`, `tests/` 及既有业务仓）  
> **核心代码交付**：`s92:/root/URA-repro/ura/{__init__,interfaces,morphology,fk}.py`、`s92:/root/URA-repro/ura/bench/{__init__,clips,metrics,mismatch_env,collector,baselines}.py`、`s92:/root/URA-repro/scripts/run_baselines.py`  
> **数据与日志落盘**：`s92:/root/autodl-tmp/URA-repro-data/baselines/`（完整 JSON 报告、4 分钟黑盒交互 Buffer 与 MF-PPO 权重）

---

## 1. 底层共享契约 V1 与数值精度自检

| 模块 | 核心内容 | 实测精度与验证结论 |
|---|---|---|
| `ura/interfaces.py` | 31-Slot 规范关节顺序 (`SLOT_NAMES`)、14 规范跟踪刚体、`WAVState`（68-D 本体观测 `o_t`、4-D 基底估计 `S_t`、74-D 状态增量与可微 `integrate_state`）、50 步历史切分（`H_old`: 8 帧 `[-49..-14]`，`H_recent`: 10 帧 `[-9..0]`）、参考窗偏移采样 `{0..4} ∪ {u~U(5..33)}` | `compute_state_delta` $\leftrightarrow$ `integrate_state` 往返误差：位置 `1.19e-7 m`、关节 `0.00`、旋转 `1.62e-7 rad`；`delta` 梯度有限非零 |
| `ura/morphology.py` | 31-Slot 映射 + 722-D 无量纲物理描述符 $\kappa_r$（$31\times23 + 9$，以 $h,m,g$ 归一化），支持 `adam_v2`（25-DoF, 58.75 kg, $h=1.65\text{ m}, r=1.299$）与 `unitree_g1`（29-DoF, 33.34 kg, $h=1.27\text{ m}, r=1.000$，原生读取 `mjlab` 内置 `g1.xml`），含标称规格随机化构造器 `sample_randomized_morphology` | Adam V2 腰部精确按名映射到规范槽位 `waistRoll->13, waistPitch->14, waistYaw->12`；空槽位严格置 `0.0`；$\kappa_r$ 全部有限 |
| `ura/fk.py` | 纯 PyTorch 可微 `DifferentiableFK`，支持 14 跟踪刚体世界位姿 `body_pos_w (B,14,3)`、`body_quat_w (B,14,4)`、`body_rot_w (B,14,3,3)` 及解析线/角速度 `forward_with_vel` | 32 组随机位姿对比 `mujoco.mj_forward` + `mj_objectVelocity`：**Adam V2** `pos 3.83e-7 m / rot 4.96e-7 rad / linvel 8.68e-7 m/s / angvel 1.33e-6 rad/s`；**Unitree G1** `pos 2.68e-7 m / rot 5.20e-7 rad / linvel 4.61e-7 m/s / angvel 1.09e-6 rad/s`；全输入梯度通畅 |

---

## 2. 黑盒 Hardware-Mismatch“准真机”目标环境与评测集协议

### 2.1 三套硬件失配目标环境（`ura/bench/mismatch_env.py`）

严格黑盒隔离：所有真实物理失配参数仅在私有 `_apply_hidden_mismatch()` 中写入 MuJoCo-Warp 扩展场（`expand_model_fields` + `mjwarp.set_const`）与私有执行器包装层，**绝不通过任何公开 API 或观测字典泄漏**。

| 配置名 | 目标物理含义 | 精确隐式失配参数（严格黑盒，不进入 $\kappa_r$ 或观测） |
|---|---|---|
| **`nominal`** | 无失配清洁基线 | 标称 Adam V2（58.75 kg，0 延迟，0 死区，标称增益/摩擦） |
| **`suite_a_worn`** | 对齐 URA 论文主仿真磨损关节协议 | 双腿髋+膝 8 关节额外添加 $+2 K_d$ 粘滞磨损阻尼（**总阻尼 $3\times K_d$**）+ 下肢 12 关节干摩擦 `dof_frictionloss` **`2.5×`** |
| **`suite_b_aged`** | 复合老化“准真机”极端失配 | 8 髋膝 $3\times K_d$ 磨损 + 下肢干摩擦 **`2.5×`** / 上肢 **`1.5×`** + 电机力矩与四象限 T-N 包络 / `kp` / `kd` 全面衰减至 **`0.72×`** + 执行器通信延迟 **4 子步（20 ms）** + 机械间隙死区滞回 **$\pm 0.02\text{ rad}$** + 躯干 (`waistYaw_link`) 额外负载 **`+6.0 kg`**（惯量等比缩放）与质心偏移 **`(+0.06, +0.04, +0.03) m`** |

### 2.2 20 条评测集切片构成（`ura/bench/clips.py`，50 Hz）

- **Hard-Dance Suite（5 条高难舞蹈）**：`dance1_subj2_peak20s`（`lafan1_extra__dance1_subject2` `[3211:4211]` 峰值 20 s 切片，平均 `dq_rms=2.72`）、`dance2_subj2_peak20s`（`[2402:3402]` 峰值 20 s）、`nas_wubot_013`（18.5 s 武术舞）、`nas_zhiyuan_003`（10.3 s 深蹲舞）、`nas_t800_007`（10.3 s 6.07 rad/s 高速自旋）。（另保留全长版 `HARD_DANCE_FULL_CLIPS` 供长程漂移验证。）
- **Agile Suite（5 条高动态敏捷）**：`lafan_jumps1_s1`（10.0 s 腾空急转）、`lafan_fight_s1_peak20s`（`[2598:3598]` 20 s 格斗跳跃）、`bones_spin270_012`（6.0 s 270°急停变向）、`bones_burpee_002`（10.3 s 波比跳）、`lafan_sprint1_s4`（6.0 s 5.12 m/s 冲刺）。
- **Held-Out Generalization Suite（10 条零重叠留出动作，共 143.1 s）**：5 条 `100style` 风格行走 + 2 条 `lafan1__walk3` + 3 条 `nas_mocap` 转向动作，严格检验通用适配的**防遗忘能力**。

### 2.3 指标定义核验（`ura/bench/metrics.py`，严格对齐 `SPEC.md §7.3`）

- **Success (%)**：无跌倒、完播全片，且所有存活帧 14 跟踪刚体相对帧 0 对齐参考的最大全局偏差 $\le 0.5 r$（Adam V2 为 $0.5 \times 1.299 = 0.650\text{ m}$）。
- **Fall (%)** 与 **Completion (%)**：触发跌倒终止的片段占比；以及 `alive_steps / full_clip_steps × 100%`（严格以完整参考片段总帧数为分母）。
- **MPJPE (cm)**：每帧去除骨盆平移与航向角后 13 非根刚体局部均值误差；**EE (cm)**：4 末端刚体（双腕 + 双踝）局部误差。
- **G-MPJPE (cm) & P95 (cm)**：仅在帧 0 对齐水平骨盆 $(x_0,y_0)$ 与航向角 $\psi_0$，在全存活帧上统计 14 刚体全局误差均值与 95 分位。
- **Joint MAE / RMSE (rad)**、**Root Height MAE (cm)**、**Root Yaw MAE (deg)**：均在激活 25 关节与存活帧上统计。

---

## 3. 核心量化基线结果

### 3.1 Baseline ①：Zero-Shot 原 250k Adam V2 跟踪器（`ckpt_250000.pt`）

| 环境配置 | 评测套件 | Succ (%) $\uparrow$ | Fall (%) $\downarrow$ | Comp (%) $\uparrow$ | MPJPE (cm) $\downarrow$ | G-MPJPE (cm) $\downarrow$ | G-P95 (cm) $\downarrow$ | J.MAE (rad) $\downarrow$ | J.RMSE (rad) $\downarrow$ | dZ (cm) $\downarrow$ | dYaw (°) $\downarrow$ | EE (cm) $\downarrow$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`nominal`** | Hard-Dance (5) | **60.0** | **0.0** | **100.0** | **1.68** | **32.65** | **51.57** | **0.0345** | **0.0486** | **0.74** | **0.98** | **2.85** |
| **`nominal`** | Agile (5) | **40.0** | **0.0** | **100.0** | **1.91** | **51.94** | **108.09** | **0.0404** | **0.0625** | **1.05** | **1.09** | **3.13** |
| **`nominal`** | Held-Out (10) | **70.0** | **0.0** | **100.0** | **1.17** | **30.52** | **49.16** | **0.0260** | **0.0469** | **0.48** | **0.66** | **1.95** |
| **`suite_a_worn`** | Hard-Dance (5) | 20.0 | 20.0 | 88.1 | 3.88 *(+131%)* | 82.22 *(+152%)* | 173.85 | 0.0617 | 0.1009 | 1.72 | 2.79 | 6.25 |
| **`suite_a_worn`** | Agile (5) | 20.0 | 20.0 | 92.9 | 6.93 *(+263%)* | 99.17 *(+91%)* | 223.82 | 0.0977 | 0.1758 | 3.19 | 8.87 | 10.38 |
| **`suite_a_worn`** | Held-Out (10) | 20.0 | 0.0 | 100.0 | 1.74 *(+49%)* | 59.24 *(+94%)* | 98.11 | 0.0346 | 0.0592 | 0.60 | 1.32 | 2.94 |
| **`suite_b_aged`** | Hard-Dance (5) | **0.0** | **100.0** | **12.0** | **9.22** *(+449%)* | 39.30* | 112.78* | **0.1143** | **0.1859** | **5.11** | **5.97** | **14.28** |
| **`suite_b_aged`** | Agile (5) | **0.0** | **100.0** | **34.5** | **8.29** *(+334%)* | 45.62* | 102.53* | **0.0968** | **0.1599** | **4.57** | **7.82** | **12.65** |
| **`suite_b_aged`** | Held-Out (10) | **0.0** | **100.0** | **32.0** | **8.27** *(+607%)* | 69.52* | 160.88* | **0.1162** | **0.2083** | **4.73** | **5.45** | **11.94** |

> *\*存活偏差说明*：在 `suite_b_aged` 上，Zero-Shot 策略在所有 20 条动作中均于早期迅速跌倒（Hard-Dance 平均仅存活 `12.0%` 即 1.3–2.6 s），因此仅在存活帧上统计的累积全局漂移 `G-MPJPE` 数值上小于完播 100% 的 `suite_a_worn`；评估 `suite_b_aged` 恢复效果时必须将 **Success%、Fall%、Completion%、MPJPE、Joint MAE** 作为首要指标！

#### 核心 10 条动作 Zero-Shot 逐条明细（`suite_a_worn` vs `suite_b_aged`）

| 动作 ID | 套件 | `suite_a_worn` Comp / Fall / MPJPE / G-MPJPE | `suite_b_aged` Comp / Fall / MPJPE / G-MPJPE |
|---|---|---|---|
| `dance1_subj2_peak20s` | Hard-Dance | `100.0%` / No / `4.51 cm` / `161.71 cm` | `6.8%` / **Fall** / `9.39 cm` / `33.48 cm` |
| `dance2_subj2_peak20s` | Hard-Dance | `40.7%` / **Fall** / `7.72 cm` / `55.32 cm` | `7.6%` / **Fall** / `8.38 cm` / `23.67 cm` |
| `nas_wubot_013` | Hard-Dance | `100.0%` / No / `2.95 cm` / `119.88 cm` | `7.7%` / **Fall** / `9.68 cm` / `38.34 cm` |
| `nas_zhiyuan_003` | Hard-Dance | `100.0%` / No (**Succ**) / `2.14 cm` / `14.39 cm` | `12.6%` / **Fall** / `9.13 cm` / `42.67 cm` |
| `nas_t800_007` | Hard-Dance | `100.0%` / No / `2.09 cm` / `59.78 cm` | `25.1%` / **Fall** / `9.54 cm` / `58.33 cm` |
| `lafan_jumps1_s1` | Agile | `64.3%` / **Fall** / `10.60 cm` / `87.94 cm` | `30.5%` / **Fall** / `8.47 cm` / `36.69 cm` |
| `lafan_fight_s1_peak20s` | Agile | `100.0%` / No / `9.12 cm` / `285.20 cm` | `7.6%` / **Fall** / `12.21 cm` / `93.12 cm` |
| `bones_spin270_012` | Agile | `100.0%` / No / `5.47 cm` / `67.17 cm` | `30.7%` / **Fall** / `7.11 cm` / `34.07 cm` |
| `bones_burpee_002` | Agile | `100.0%` / No (**Succ**) / `3.66 cm` / `24.96 cm` | `16.7%` / **Fall** / `7.93 cm` / `35.73 cm` |
| `lafan_sprint1_s4` | Agile | `100.0%` / No / `5.80 cm` / `30.60 cm` | `87.0%` / **Fall** / `5.73 cm` / `28.51 cm` |

---

### 3.2 Baseline ②：4 分钟无模型黑盒微调基线（Model-Free PPO，严格 12,000 步 @ 50 Hz）

严格控制变量：总黑盒交互预算 **精确等于 4.0 分钟 = 12,000 步**（分 4 轮在线采集 × 3,000 步，`estimator_mode="low"`），零特权访问（仅用 `DifferentiableFK` 解析无特权奖励 + 无特权 Value MLP），冻结 `enc`、`obs_norm`、`goal_norm`，**仅更新与 URA 完全相同的 `policy.dec` 参数**。

| 目标环境 | MF-PPO 模式（4 min = 12,000 步） | 评测套件 | Succ (%) $\uparrow$ | Fall (%) $\downarrow$ | Comp (%) $\uparrow$ | MPJPE (cm) $\downarrow$ | G-MPJPE (cm) $\downarrow$ | G-P95 (cm) $\downarrow$ | J.MAE (rad) $\downarrow$ | EE (cm) $\downarrow$ | 对比 Zero-Shot 变化 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`suite_a_worn`** | Generalist (`core_10`, `bc=0.2`) | Hard-Dance | 40.0 | 0.0 | 100.0 | 3.69 | 135.84 | 223.42 | 0.0610 | 6.12 | 跌倒降为 0，但 **G-MPJPE 恶化 +65%** |
| **`suite_a_worn`** | Generalist (`core_10`, `bc=0.2`) | Agile | 20.0 | **60.0** | **61.5** | 8.28 | 43.55* | 104.73* | 0.0993 | 11.97 | **严重退化**：跌倒 `20%→60%`，MPJPE `6.93→8.28 cm` |
| **`suite_a_worn`** | Generalist (`core_10`, `bc=0.2`) | Held-Out | **10.0** | 0.0 | 100.0 | **2.83** | **120.47** | 186.10 | 0.0468 | 4.66 | **明显遗忘**：Succ `20%→10%`，G-MPJPE 翻倍 |
| **`suite_a_worn`** | Dance-Spec (`hard_dance`, `bc=0.0`) | Hard-Dance | **0.0** | **100.0** | **27.0** | **11.38** | 76.91* | 170.59* | 0.1887 | 17.37 | 无 BC 锚定时高方差策略梯度导致策略崩溃 |
| **`suite_a_worn`** | Dance-Spec (`hard_dance`, `bc=0.0`) | Held-Out | 0.0 | 20.0 | 89.7 | 8.78 | 274.90 | 449.27 | 0.1606 | 14.51 | 严重灾难性遗忘 |
| **`suite_b_aged`** | Generalist (`core_10`, `bc=0.2`) | Hard-Dance | 0.0 | **100.0** | 16.2 | 9.53 | 47.44* | 116.31* | 0.1155 | 14.13 | 无法恢复（MPJPE `9.22→9.53 cm`） |
| **`suite_b_aged`** | Generalist (`core_10`, `bc=0.2`) | Agile | 0.0 | **100.0** | 36.6 | 10.26 | 60.74* | 144.17* | 0.1174 | 14.90 | 无法恢复（MPJPE `8.29→10.26 cm`） |
| **`suite_b_aged`** | Generalist (`core_10`, `bc=0.2`) | Held-Out | 0.0 | **100.0** | 26.8 | 8.69 | 47.33* | 137.05* | 0.1106 | 12.29 | 无法恢复（Comp `32.0%→26.8%`） |
| **`suite_b_aged`** | Dance-Spec (`hard_dance`, `bc=0.0`) | Hard-Dance | 0.0 | **100.0** | 11.7 | 11.49 | 42.03* | 107.02* | 0.1752 | 17.29 | 策略完全崩溃 |
| **`suite_b_aged`** | Dance-Spec (`hard_dance`, `bc=0.0`) | Held-Out | 0.0 | **100.0** | 22.0 | 11.76 | 52.00* | 102.62* | 0.1717 | 17.90 | 策略完全崩溃 |

---

## 4. 关键基线洞察与对 URA 适配的直接启示

1. **硬件失配基准梯度清晰、真实有效**：
   - `nominal` 下 250k Adam V2 实现 **0% 跌倒 / 100% 完播 / 1.17–1.91 cm MPJPE**；
   - `suite_a_worn`（对齐 URA $3\times K_d$ 磨损协议）使 MPJPE 飙升 **+131%（Hard-Dance）至 +263%（Agile）**、G-MPJPE 飙升至 **82–99 cm**、Success 暴跌至 **20%**；
   - `suite_b_aged`（复合老化准真机）使 Zero-Shot **100% 跌倒**（Hard-Dance 仅存活 **12.0%**，MPJPE 飙升 **4.5–7×**）。
2. **4 分钟无模型微调（MF-PPO）彻底暴露样本效率瓶颈**：
   - 仅 12,000 步（每轮 3,000 步）黑盒交互对高维连续全身控制（25-DoF、4.61M 解码器参数）而言远低于无模型策略梯度的样本收敛下限：无 BC 锚定时高方差梯度直接摧毁策略，加 BC 锚定后依然在 `agile` 与 `held_out` 上出现显著退化/遗忘，且完全无法解决 `suite_b_aged`。
   - 这为验证 **URA（预训练 WAV 先验 + 4 分钟无特权 WM 校准 + $T=32$ 步可微想象 BPTT）** 在极小样本预算下的低方差解析梯度优势建立了最清晰、最公平的定量对照标尺。
3. **可直接供 `ura-core` 复用的 4 分钟黑盒采集 Buffer**（全部位于 `s92:/root/autodl-tmp/URA-repro-data/baselines/`，零特权字段，按 episode 连续排序）：
   - `buffer_4min_suite_a_worn_core10.pt`（12,000 步，25 eps，4 falls）
   - `buffer_4min_suite_a_worn_hard_dance.pt`（12,000 步，21 eps，4 falls）
   - `buffer_4min_suite_b_aged_core10.pt`（12,000 步，119 eps，109 falls）
   - `buffer_4min_suite_b_aged_hard_dance.pt`（12,000 步，149 eps，144 falls）
   - 完整 JSON 与权重：`baselines_full_report.json`、`zeroshot_results.json`、`mf_ppo_results.json`、`mf_ppo_4min_{gen,dance}_{suite_a_worn,suite_b_aged}.pt`。
