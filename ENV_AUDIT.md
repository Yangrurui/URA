# s92 算力、环境栈、预训练跟踪器与多本体资产审计报告 (`ENV_AUDIT.md`)

> **审计时间**：2026-12-25  
> **目标节点**：`s92`（`autodl-container-828f41a185-3445e123`，通过 `ssh -S none s92` 访问）  
> **审计原则**：严格只读审计所有既有资产目录（`/root/PartyMimic`、`/root/differential_policies`、`/root/MotiForge*`、`/root/autodl-tmp/adam_v2_avatar_v1_velfix`），零原地修改；冒烟验证脚本全部隔离在 `s92:/root/URA-repro/tmp_audit/` 下，结果真实可复现。  
> **对齐基线**：与 [SPEC.md](file:///root/autodl-tmp/workspaces/s92-URA/SPEC.md)（URA `arXiv:2612.29055` 工程规格）全面对齐。

---

## 1. s92 硬件算力与软件栈核验

### 1.1 计算、内存与存储资源

| 资源项 | 实测规格 | 当前可用状态 |
|---|---|---|
| **GPU** | **6× NVIDIA GeForce RTX 4090（48 GB 魔改版，49,140 MiB/卡）** | **全部 6 卡空闲**（0% Util，15–17 MiB 占用）；Driver `580.126.09`，CUDA `13.0`，TDP `450 W/卡` |
| **CPU** | 2× Intel Xeon Gold 6530（2 Socket × 32 Core × 2 Thread = **128 vCPU**，4 NUMA 节点） | 空闲 |
| **内存** | **125 GiB** RAM（+ 2.0 GiB Swap） | **117 GiB 可用**（6.4 GiB 已用，81 GiB buff/cache） |
| **根分区 `/`** | `overlay`（底层 `/dev/nvme0n1p2`，总计 `3.6 TB`） | **1.9 TB 可用**（46% 已用） |
| **数据盘 `/root/autodl-tmp`** | `/dev/nvme0n1p2` 直挂（无 overlayfs 写时复制开销） | **1.9 TB 可用**（46% 已用） |
| **共享存储 `/mnt/jfs`** | JuiceFS 共享盘（包含历史动捕/重定位数据集与运行备份） | 只读参考可用（不建议作为高频本地读写缓存） |
| **OS / Kernel** | Ubuntu 22.04 LTS / Linux `6.8.0-57-generic` (`x86_64`) | `uv`（`/root/.local/bin/uv`）与 `conda`（`/root/miniconda3`）均可用 |

### 1.2 Python 环境与机器人仿真/ML 栈盘点

| 环境路径 | Python | PyTorch / JAX | 仿真器 / 物理后端 | 其他关键库 | 适用性评估 |
|---|---|---|---|---|---|
| **`/root/PartyMimic/.venv`** | `3.13.18` | **`torch 2.9.0+cu128`**（6 GPU 可见） | **`mujoco 3.11.0`**、**`mujoco_warp 3.11.0`**、**`warp 1.16.0`**、**`mjlab >= 1.6.0`** | `rsl_rl`、`triton 3.5.0`、`numpy 2.5.4`、`scipy 1.18.1` | **首选基础环境**：纯 PyTorch + MJLab + MuJoCo-Warp，原生加载 250k Adam V2 跟踪器，单卡 117k env-steps/s |
| `/root/differential_policies/.venv` | `3.12.16` | **`jax 0.11.1`** + `jaxlib 0.11.1` + `flax 0.12.9`（无 PyTorch） | **`mujoco 3.13.0`**、**`mujoco_warp 3.12.0`**（含可微 PR #1535）、`warp 1.18.0`、`brax 0.9.4` | `mujoco-menagerie 2026.9.0`（内置 9 个人形）、`optax`、`numpy 2.3.5` | JAX/SHAC 生态；与 PyTorch WAV 训练存在跨框架割裂；可复用其 LAFAN34 数据及 `mujoco-menagerie` 人形资产 |
| `/root/MotiForge/.venv` | `3.12.16` | `torch 2.6.0+cpu`（无 CUDA） | `mujoco 3.6.0` | `numpy 2.5.5`、`scipy 1.18.1` | 仅用于离线重定位/几何处理 |
| `/root/miniconda3` (`base`) | `3.12.3` | `torch 2.8.0+cu128`（6 GPU 可见） | 未装 MuJoCo / Warp | `triton 3.4.0`、`numpy 2.3.2` | 仅基础 PyTorch |

> **关键缺口核验**：s92 上**未安装** `IsaacGym`、`IsaacLab`、`Genesis` 或 `mujoco_mjx`（仅 `differential_policies/.venv` 含 `mujoco-mjx 3.13.0`）。因此 **MuJoCo-Warp + MJLab（PyTorch）** 是 s92 上唯一无需重装底层驱动/引擎即可立即开跑的高吞吐 GPU 物理底座。

---

## 2. 深度只读审计：`/root/PartyMimic` 与 250k Adam V2 跟踪器

### 2.1 仿真后端、控制频率与机器人规格

- **仿真后端**：`mjlab` + `mujoco_warp 3.11.0`（CUDA Graph 兼容；Newton 求解器，`integrator="implicitfast"`，`cone="pyramidal"`，`iterations=100`，`ls_iterations=50`，`tolerance=1e-6`；`--mjw_fast` 提供物理严格等价的 AABB-plane 裁剪 + 融合树/步进内核）。
- **频率与步长**：
  - 策略控制频率：**50 Hz**（`CONTROL_DT = 0.02 s`）
  - 物理仿真频率：**200 Hz**（`PHYSICS_DT = 0.005 s`，`DECIMATION = 4`）
- **机器人本体**：**PNDbotics Adam V2**（`/root/PartyMimic/assets/adam_v2/adam2_0731.xml`）
  - `nq = 32`（7 freejoint + 25 铰链）、`nv = 31`、`J = 25 DoF`、总质量 **`58.75 kg`**（其中 `base_link = 3.713 kg`、`waistYaw_link = 13.812 kg` 占 23.5%）、27 刚体 / 69 碰撞几何（双足各 8 个胶囊 `left/right_sole_capsule_[1-8]`）。
  - **14 个跟踪刚体 (`TRACKED_BODIES`)**：`base_link`, `waistYaw_link`, `shoulderRoll_{left,right}_link`, `elbow_{left,right}_link`, `wristYaw_{left,right}_link`, `hipRoll_{left,right}_link`, `knee_{left,right}_link`, `ankleRoll_{left,right}_link`（与 URA 14 跟踪刚体完全一一对应）。

### 2.2 精确 25-DoF 关节顺序、PD 与四象限力矩-速度包络参数

控制律：`q_target = default_q + joint_offset + action_scale * a`，底层执行器为 **`TorqueSpeedEnvelopeActuator`**（显式 PD + 四象限驱动/再生制动 T-N 包络裁剪，按实机 `V_bus = 43.6 V` 标定）：

| 索引 | 关节名（精确顺序） | 对应 URA 31-Slot | `default_q` (rad) | `kp` (Nm/rad) | `kd` (Nm·s/rad) | `armature` | `action_scale` | 驱动/制动峰值力矩 (Nm) | 转速上限 (rad/s) | MJCF 基准 `frictionloss` / `damping` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0, 6 | `hipPitch_{left,right}_joint` | L/R Hip Pitch | `-0.22` | `300.0` | `8.0` | `0.120` | `0.2625` | `295 / 315` | `11.40` | `1.05 / 0.08` |
| 1, 7 | `hipRoll_{left,right}_joint` | L/R Hip Roll | `0.00` | `350.0` | `10.0` | `0.475` | `0.13571` | `190 / 200` | `8.10` | `1.45 / 0.48` |
| 2, 8 | `hipYaw_{left,right}_joint` | L/R Hip Yaw | `0.00` | `250.0` | `6.0` | `0.475` | `0.1900` | `170 / 180` | `8.10` | `1.45 / 0.48` |
| 3, 9 | `knee_{left,right}_joint` | L/R Knee | `+0.42` | `300.0` | `8.0` | `0.120` | `0.2625` | `320 / 340` | `11.40` | `1.05 / 0.08` |
| 4, 10 | `anklePitch_{left,right}_joint` | L/R Ankle Pitch | `-0.20` | `120.0` | `3.5` | `0.236` | `0.14583` | `78 / 82` | `10.00` | `0.80 / 0.25` |
| 5, 11 | `ankleRoll_{left,right}_joint` | L/R Ankle Roll | `0.00` | `80.0` | `2.5` | `0.099` | `0.21875` | `35 / 36` | `15.00` | `0.80 / 0.25` |
| 12–14 | `waist{Roll,Pitch,Yaw}_joint` | Waist Roll/Pitch/Yaw | `0.00` | `250.0` | `8.0` | `0.245` | `0.0860` | `100 / 108` | `9.05` | `2.60 / 0.95` |
| 15, 20 | `shoulderPitch_{left,right}_joint` | L/R Shoulder Pitch | `0.00` | `80.0` | `4.0` | `0.245` | `0.26875` | `82 / 86` | `11.30` | `2.60 / 0.95` |
| 16, 21 | `shoulderRoll_{left,right}_joint` | L/R Shoulder Roll | `±0.15` | `80.0` | `4.0` | `0.245` | `0.26875` | `86 / 92` | `10.60` | `2.60 / 0.95` |
| 17, 22 | `shoulderYaw_{left,right}_joint` | L/R Shoulder Yaw | `0.00` | `80.0` | `4.0` | `0.245` | `0.26875` | `86 / 92` | `10.60` | `2.60 / 0.95` |
| 18, 23 | `elbow_{left,right}_joint` | L/R Elbow | `-0.30` | `60.0` | `3.0` | `0.155` | `0.2625` | `72 / 76` | `10.60` | `2.15 / 0.55` |
| 19, 24 | `wristYaw_{left,right}_joint` | L/R Wrist Yaw | `0.00` | `50.0` | `2.5` | `0.155` | `0.1500` | `70 / 74` | `10.60` | `2.15 / 0.55` |

> **URA 31-Slot 映射注意**：Adam V2 激活 **25 / 31** 槽位（空缺 6 槽：`head_yaw`, `head_pitch`, `{left,right}_wrist_roll`, `{left,right}_wrist_pitch`，对应掩码 $m_j=0$）；且注意腰部顺序在 Adam V2 中为 `Roll, Pitch, Yaw`（在 G1 中为 `Yaw, Roll, Pitch`），映射桥接层必须按关节名严格对齐！

### 2.3 网络结构、权重格式与观测空间精确拆解

检查点路径：`/root/PartyMimic/logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0/`
- **`ckpt_250000.pt`**（52.7 MB）：包含 `pi`（EMA 评估策略）、`pi_live`、`wm`、`iteration=250000`、`wall_time=5439.3s`（1.51 h，6×4090 完成 25.6 亿步）、`sim_steps=2,560,655,360`、`args`。
- **`last.pt`**（91.7 MB）：额外包含 `critic` 及 `opt_wm`/`opt_pi`/`opt_v` 优化器状态。
- **`export/`**：已导出可直接真机部署的 `adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k.onnx`（21.4 MB）+ `.yaml` + `.check.npz`。

#### 网络拓扑与参数量
| 模块 | 结构与激活 | 输入/输出维度 | 参数量 | 备注 |
|---|---|---|---:|---|
| **Actor (`Policy`)** | Encoder MLP: `65 -> 1024 -> 512 -> 256 -> 32` (`tanh`)；Decoder MLP: `32 + 10×87 (=902) -> 2048 -> 1024 -> 512 -> 256 -> 25` + `ref_skip` 残差跳跃 `a = dec(z, o) + (q_ref(f+1) - q0) / alpha` | `obs_hist: (B, 10, 87)` + `goal: (B, 65)` $\to$ `a: (B, 25)` | **5,342,009** | 带 `obs_norm(87)` 和 `goal_norm(65)`；**结构天然匹配 URA 外部编码器-解码器策略适配（冻结 `enc` + 归一化统计，仅通过 WAV 可微想象更新 `dec`）** |
| **PartyMimic WM**（仅基线参考） | 3 层 LN-MLP: `302 -> 1024 -> 1024 -> 1024 -> 62`（结构化半隐式漂移积分，`prev_action_steps=2`） | `[inv(63), a(25), a_prev(25), a_prev2(25), xi_n(164)] = 302` $\to$ `delta(62)` | **2,479,166** | **注意**：PartyMimic 自带 WM 依赖 164-D 特权 `xi_n`，无法直接用于黑盒真机适配——这正是 URA 无特权 WAV 世界模型的核心价值！ |
| **Critic (`last.pt`)** | MLP: `953 -> 256 -> 128 -> 1` + `RunningNorm(953)` | `critic_features(303) + critic_goal(K=10: 650) = 953` $\to$ `V(1)` | ~279k | 依赖特权 `xi` 与全局身体误差，仅训练期使用 |

#### 观测空间严格权限拆解（非特权 vs 参考目标 vs 特权量）

| 通道类别 | 组成字段 | 精确维度 | 是否真实可测（无特权）？ | 消费者 |
|---|---|---:|:---:|---|
| **A. 非特权本体观测 `o_t`**（每步 87-D，历史堆叠 10 步 = 870-D） | `q - default_q` (25) + `qd` (25, 噪声 $\sigma=0.60$) + `ang_vel_body` (3, 陀螺仪 $\sigma=0.25$) + `g_body = -R^T e_z` (3, IMU 重力投影) + `a_prev` (25) + `rel_rot6d = mat_to_6d(R^T R_ref)` (6, 当前机身相对参考姿态，仅需 IMU 航向对齐) | **87** | **100% 真实可测（无特权）**（无全局根位置、无全局线速度、无物理参数） | **Actor (`Policy`)** |
| **B. 参考动作目标 `g_t`**（`K=1` 未来 1 帧） | 仅由参考动作离线计算：`dp_ref` (3, 航向系) + `rot6d_ref` (6) + `root_v_local_ref` (3) + `root_w_local_ref` (3) + `q_ref(f+1)` (25) + `0.1 * qd_ref(f+1)` (25) | **65** | **100% 非特权**（纯参考轨迹，不依赖机器人真实全局位置） | **Actor (`Policy`)** |
| **C. 仿真特权物理向量 `xi`**（仅训练期 WM/Critic） | `friction`(1), `joint_offset`(25), `com`(3), `com_mass`(1), `upper_inertia`(1), `solref`(2), `kp`(25), `kd`(25), `armature`(25), `damping`(25), `frictionloss`(25), `action_delay`(1), `imu_tilt`(2), `gyro_bias`(3) | **164** | **严格特权（禁止进入 URA WAV 或适应期策略）** | 仅 PartyMimic 原训练 WM/Critic |
| **D. 特权 Critic 状态** | `inv(63)`（含真值根高 `z` 与真值机身线速度 `v`）+ `q_ref-q`(25) + `e_body`(14×3=42) + `e_root`(3) + `rel`(6) + `xi`(164) + `critic_goal(K=10)`(650) | **953** | **严格特权** | 仅 PartyMimic 原训练 Critic |

### 2.4 既有 250k 评估指标与单卡只读冒烟实测

- **官方既有全库评估结果**（4,893 条动作）：
  - 无 DR（`ckpt_250000_eval.json`）：`norm_return = 0.8912`（帧加权 `0.8968`），失败 **`32 / 4,893`（0.65%）**。
  - 自带 `s2r_v4` DR（`ckpt_250000_eval_dr-self_x1.json`）：`norm_return = 0.8593`（帧加权 `0.8614`），失败 **`33 / 4,893`（0.67%）**。
- **GPU 0 实测冒烟结果**（脚本：`s92:/root/URA-repro/tmp_audit/smoke_partymimic.py`，只读加载 `ckpt_250000.pt` + 4 条高难舞蹈/敏捷动作，stock `TrackingSim` 无 `--mjw_fast`）：
  - Checkpoint + 4 条动作加载耗时：**`0.76 s`**；Policy 与 WM 前向输出全部 `finite=True`（WM 单步根位移预测 `0.0099 m`）。
  - 吞吐实测（RTX 4090 48GB 单卡）：
    | 并行环境数 `N` | 步数 | 总耗时 (s) | 单控制步耗时 (ms/step) | 吞吐 (env-steps/s) | 平均归一化回报 | 数值有限性 |
    |---:|---:|---:|---:|---:|---:|:---:|
    | `1` | `1,000` | `17.143` | `17.143` | `58` | `0.9588` | `True` |
    | `64` | `200` | `3.426` | `17.130` | `3,736` | `0.9013` | `True` |
    | `512` | `200` | `3.530` | `17.652` | `29,005` | `0.9013` | `True` |
    | **`2,048`** | `200` | `3.480` | **`17.398`** | **`117,715`** | `0.9013` | `True` |
  - 原位物理参数扰动钩子实测：成功在 GPU 上直接修改 `sim.model.dof_frictionloss`、`dof_damping`、`body_mass`、`body_ipos` 以及 `TorqueSpeedEnvelopeActuator.{stiffness, damping, force_limit}` 后无报错完成仿真步进（`finite=True`）。

---

## 3. 深度只读审计：`/root/autodl-tmp/adam_v2_avatar_v1_velfix` 动作库与高难评测集候选

### 3.1 格式、规模与时长分布

- **目录现状**：
  - `clips/`：**`4,566` 条**可用清洗后 `.npz` 动作（`excluded/` 有 103 条，`excluded_dirty/` 有 327 条；原 `audit_summary.json` 记录筛选前 4,893 条 / 16.683 h）。
  - 总帧数：**`2,856,604` 帧**（统一 `50.0 Hz`），总有效时长 **`15.870 小时`**。
- **`.npz` 文件格式**（5 个标准键）：
  - `framerate`: `()` `float64` (`50.0`)
  - `joint_names`: `(25,)` `<U25`（与 `adam2_0731.xml` 25 关节顺序一致）
  - `joint_pos`: `(T, 25)` `float32`
  - `base_pos_w`: `(T, 3)` `float32`
  - `base_quat_w`: `(T, 4)` `float32` (`wxyz`)
- **时长分布（4,566 条）**：`min = 1.50 s` (75 帧)，`p10 = 4.82 s`，`p25 = 6.00 s`，**中位数 `9.32 s` (466 帧)**，`p75 = 11.66 s`，`p90 = 20.00 s`，`p95 = 47.26 s`，`max = 273.14 s` (13,657 帧)。
- **16 个数据来源分布**：`snapmogen` (1,376)、`100style` (627)、`bones_seed` (581)、`intermimic_omomo_palm_v2` (571)、`snapmogen_sports` (312)、`nas_mocap` (277)、`behave` (206)、`chois_mop_vacuum` (120)、`interhuman_extra` (112)、`bones_seed_sports` (103)、`cmu_sports` (93)、`hodome` (90)、`lafan1` (60)、`interhuman` (20)、`lafan1_extra` (12)、`sfu_sports` (6)。

### 3.2 精选 10 条高难度舞蹈 / 高动态敏捷核心评测集候选

基于全库 4,566 条动作的运动学特征扫描（关节速度均方根 `dq_rms`、峰值 `dq_max`、机身 95 分位角速度 `rw_p95`、水平线速度 `rv_xy_p95`、垂直速度 `vz_max`、根高跨度 `Δz`）并交叉核验 250k 策略在 Clean $\to$ DR 下的回报衰减，推荐以下 **10 条核心评测集候选**（全部在无失配下 100% 完播，且对硬件失配高度敏感）：

| # | 文件名（位于 `clips/`，省略 `.npz`） | 帧数 / 时长 | `dq_rms` / `dq_max` (rad/s) | `rw_p95` (rad/s) | `rv_xy95` / `vz_max` (m/s) | `Δz` (m) | 250k Clean→DR 回报 | 动作类型与高难动态特征 |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **`lafan1_extra__dance1_subject2`** | `6,575` / `131.5 s` | `2.25` / `8.1` | `3.84` | `1.09` / `1.73` | `0.61` | `0.843 → 0.789` (-0.054) | **LAFAN1 经典高难长舞**（可切 10–30 s 片段或整段测长程漂移）：全库最高持续 `dq_rms`、大幅蹲起 (`0.49–1.10 m`)、频繁旋转与单腿切换 |
| 2 | **`lafan1_extra__dance2_subject2`** | `11,285` / `225.7 s` | `1.88` / `8.1` | `3.11` | `1.15` / `1.55` | `0.50` | `0.850 → 0.822` (-0.028) | **LAFAN1 长程编舞**（与 URA 论文 LAFAN1 `dance2` 直接呼应）：连续节奏性大摆臂、跨步与低重心下蹲 |
| 3 | **`nas_mocap__wuBOT_take_013_B_retargeted`** | `924` / `18.5 s` | `1.81` / `8.1` | `4.78` | `1.09` / `1.01` | `0.29` | `0.917 → 0.846` (**-0.071**) | **实采武术/舞蹈 (`wuBOT`)**：高频快转 (`4.78 rad/s`) + 爆发发力，对动力学 DR 敏感度极高（回报骤降 7.1 pts） |
| 4 | **`nas_mocap__zhiyuan_take_003_B_retargeted`** | `516` / `10.3 s` | `1.55` / `8.1` | `1.75` | `0.80` / `1.35` | `0.56` | `0.942 → 0.829` (**-0.113**) | **实采高动态蹲起舞 (`zhiyuan`)**：大幅垂直重心起伏 (`0.56 m`)，Clean 极佳 (`0.942`) 但 DR 下跌 **11.3 pts**，极佳的硬件失配标尺 |
| 5 | **`nas_mocap__T800_take_007_B_retargeted`** | `514` / `10.3 s` | `1.58` / `8.1` | **`6.07`** | `0.89` / `0.72` | `0.26` | `0.911 → 0.894` (-0.017) | **超高速自旋/格斗 (`T800`)**：`rw_p95 = 6.07 rad/s`，极度考验髋偏航/踝摩擦磨损与执行器延迟 |
| 6 | **`lafan1__jumps1_subject1__be0eb79fbef7__92-12223__clean_11042_11542`** | `500` / `10.0 s` | `1.85` / `8.1` | **`8.91`** | `2.81` / `2.03` | `0.56` | `0.844 → 0.767` (**-0.077**) | **连续腾空跳跃+急转**：高垂直起跳速度 (`2.03 m/s`) + 极端角速度 (`8.91 rad/s`)，落地冲击对力矩上限/阻尼磨损最敏感 |
| 7 | **`lafan1_extra__fightAndSports1_subject1`** | `12,258` / `245.2 s` | `1.59` / `8.1` | `3.84` | `2.39` / **`2.35`** | **`0.84`** | `0.832 → 0.785` (-0.047) | **综合格斗与体育敏捷长序列**：最大起跳/低伏跨度 (`0.84 m`)、拳击踢腿与冲刺变向 |
| 8 | **`bones_seed__jog_avoid_bump_spin_270_R_012__A186`** | `301` / `6.0 s` | `2.18` / `8.1` | `7.69` | `2.67` / `1.18` | `0.26` | `0.846 → 0.835` (-0.011) | **高速跑动 270° 急停变向自旋**：高 `dq_rms` (`2.18`) + 高角速度 (`7.69 rad/s`) + 急停摩擦考验 |
| 9 | **`bones_seed_sports__burpee_002__A359`** | `517` / `10.3 s` | `1.71` / `7.5` | `3.08` | `0.77` / `1.82` | `0.60` | `0.915 → 0.881` (-0.034) | **波比跳（深蹲-俯撑-爆发跳起）**：大力矩髋膝伸展爆发，对电机力矩限幅与阻尼翻倍极度敏感 |
| 10 | **`lafan1__sprint1_subject4__be991caa27cb__10277-12206__clean_11906_12206`** | `300` / `6.0 s` | `1.89` / `8.1` | `4.24` | **`5.12`** / `0.85` | `0.19` | `0.882 → 0.870` (-0.012) | **高速冲刺跑 (`5.12 m/s`)**：极端步频与摆腿速度，暴露执行器延迟、反电动势/力矩衰减和足底打滑 |

> **建议划分**：**#1–#5（高难舞蹈与高频自旋，含 4 min 专家级适配场景）** + **#6–#10（腾空跳/格斗/270°急停/波比跳/冲刺）** 组成 10-clip 核心高难评测集；另从 `100style` / `lafan1` 步行中取 10 条留出动作检验通用适配后的**防遗忘泛化能力**。

---

## 4. 深度只读审计：`/root/differential_policies` 与 `g1_29dof_log`

### 4.1 资产现状与可用权重核验

- **`g1_29dof_log/`**：**空目录**（无日志或 checkpoint）。
- **`saved_policies/`（实际可用权重，Flax/Brax pickle 格式）**：
  1. **`g1_mimic_lafan34_e4096_u4k`**（1.25 MB）：**G1 29-DoF LAFAN34 动作跟踪策略**，SHAC 4,096 envs × 4,000 updates，网络为 LayerNorm MLP `(512, 256, 128) -> 58`（29 mean + 29 std）+ `RunningStatisticsState(270)`；配套 50 Hz 预处理数据集 `data/lafan34_g1_50hz.npz`（34 条 LAFAN1 动作，394,406 帧，含 `dance1/2`, `fight1`, `jumps1`, `run1/2`, `sprint1`, `walk1-4`）。
  2. **`g1_mjwarp_h32_e64_10k`**（301 KB）及 `_ckpt.pkl`（8.1 MB）：G1 29-DoF 速度跟踪策略（112-D 观测，MLP `(256, 128, 64)`，非动作跟踪）。
  3. **`g1_stairs_v5..v9_*`**：爬楼梯专项策略（非全身舞蹈/动作跟踪）。

### 4.2 仿真后端、控制参数与观测空间审计

- **仿真后端**：**可微 MuJoCo-Warp 3.12（本地 PR #1535 分支 `third_party/mujoco_warp`）+ JAX 0.11.1 + Brax 0.9.4**。
- **控制与物理参数**（`envs/assets/unitree_g1/g1_mjx_mimic.xml`）：
  - `nq=36, nv=35, nu=29`，总质量 **`33.34 kg`**，控制频率 **50 Hz**（`sim_dt = 0.002 s` × `10` substeps，Euler 积分，solver `iterations=3, ls_iterations=5`）。
  - 动作空间：29-D 归一化目标（`action_scale = 0.8`，裁剪至 `ctrlrange`）。
  - PD 增益与力矩上限：髋/膝/腰/肩/肘 `kp = 75`、`damping = 2.0`，踝俯仰 `kp = 20`、`damping = 1.0`，踝滚转/腕部 `kp = 2.0`、`damping = 0.2`，统一 `frictionloss = 0.1`；力矩上限 `hip_roll/knee = 139 Nm`，`hip_pitch/yaw/waist_yaw = 88 Nm`，`ankle/waist_rp = 50 Nm`，`arm = 25 Nm`，`wrist_py = 5 Nm`。
- **观测空间审计（实际 `270-D`，源码 docstring 误标为 269-D）**：
  - 非特权本体（93-D）：`v_ang_body`(3) + `g_body`(3) + `q_cur`(29) + `qd_cur`(29) + `last_action`(29)
  - 非特权参考（122-D）：`dq_{1,5,15}`(87) + `dqd_1`(29) + `rot6d`(6)
  - **强特权全局状态（55-D，真机不可直接测量！）**：`v_lin_body`(3) + `p_base[z]`(1) + `dp_root_{1,5,15}`(9) + `14-body bpos_diff_body`(42)。
- **GPU 1 只读冒烟实测**（脚本：`s92:/root/URA-repro/tmp_audit/smoke_g1_mimic.py`，加载 `g1_mimic_lafan34_e4096_u4k`，`B=64`，200 步）：
  - 环境构建 `1.18 s`（XLA+Warp 首次 JIT 编译约 ~60 s），编译后 200 步仅 **`1.223 s`**（**`6.114 ms/ctrl-step`**，**`10,468 env-steps/s`**）；`mean_ret = 1865.37`，`qpos_mae = 0.0695 rad`，`mean_mpjpe = 0.7528 m`，`fail_frac = 0.219`，`finite = True`。
  - **局限性**：(1) 依赖 JAX/Flax 栈；(2) Actor 深度依赖 55-D 全局特权观测，违背 URA 严格无特权协议；(3) `g1_mimic_warp_jax.py` 使用未批量化的单 `mjwarp.Model`（`batch_sizes={}`），未内置每环境独立物理 DR；(4) 预训练跟踪质量较弱（200 步内已有 21.9% 触发终止，MPJPE 偏高）。

---

## 5. 深度只读审计：`/root/MotiForge`、`MotiForgeAssets` 与跨本体数据源评估

### 5.1 本地人形机器人本体盘点

1. **`/root/MotiForgeAssets`**：`assets.json` 注册了 16 个人形，但**本地磁盘实际检出 MJCF 的有 3 个本体**（其余 13 个仅有 profile JSON，无 XML/mesh）：
   | 本体 ID | DoF (`nq/nv/nu`) | 总质量 | 本地格式 | 路径 |
   |---|---:|---:|---|---|
   | **`adam_v2`** | **25** (`32/31/25`) | `58.7 kg` | MJCF + URDF | `/root/MotiForgeAssets/adam_v2/scene_motiforge.xml`（与 PartyMimic 同源） |
   | **`engineai_pm01`** | **24** (`31/30/24`) | `41.0 kg` | MJCF | `/root/MotiForgeAssets/robots/engineai_pm01/pm.xml` |
   | **`engineai_t800`** | **25** (`32/31/25`) | `84.9 kg` | MJCF | `/root/MotiForgeAssets/robots/engineai_t800/xml/serial_t800.xml` |
2. **s92 其他既有本地人形资产（零下载成本即可复用）**：
   - **`mujoco_menagerie 2026.9.0`**（已在 `/root/differential_policies/.venv` 中预装，可直接供 `PartyMimic/.venv` 复用或按需读取）：包含 **9 个直接出现在 URA 论文 61 本体/未见测试集中的标准人形**：
     - `unitree_g1`（29 DoF, 33.3 kg）、`unitree_h1`（19 DoF, 52 kg）、`booster_t1`（23 DoF, 35 kg）、`robotis_op3`（20 DoF, 3 kg）、`berkeley_humanoid`（12/22 DoF）、`toddlerbot_2xc`（22+ DoF）、`apptronik_apollo`（31 DoF, 81 kg）、**`pal_talos`**（30 DoF, 93 kg，URA 未见测试本体）、**`fourier_n1`**（23 DoF, 40 kg，URA 未见测试本体）。
   - **`/root/PartyMimic/src/partymimic/`**：已内置 `adam_v2`、`g1`、`g1mj`、`adam_sp`、`rp1` 的 `RobotSpec` 与 MJLab 执行器配置代码模板。
   - **已有重定位动作库**：
     - Adam V2：`/root/autodl-tmp/adam_v2_avatar_v1_velfix/clips`（4,566 条 / 15.87 h，50 Hz）+ `/mnt/jfs/data/adam_v2_lafan1_40_20261202/xlab_50hz`（40 条 LAFAN1）。
     - Unitree G1：`/root/differential_policies/data/lafan34_g1_50hz.npz`（34 条 LAFAN1 / 2.19 h，50 Hz）+ `lafan1_g1/`（40 条 CSV）。
     - Adam SP：`/mnt/jfs/data/adam_sp_curated_v7_clean`（参考目录）。

### 5.2 低成本跨本体 / 多动力学预训练数据源构造方案

URA 论文的核心发现是：**跨本体 + 标称参数扰动（进入 $\kappa_r$）+ 隐式动力学随机化（不进入 $\kappa_r$）**能将目标域 32 步预测 NSE 降低 37.9%、策略回报增益提升 30×。在 s92 的 6× RTX 4090 上，可按**两阶段低成本方案**构造数据源：
1. **核心 MVP（零重定位成本，立即启动）—— 多动力学“虚拟家族”+ 双本体真实动作**：
   - **本体 A（主）**：**Adam V2（25 DoF, 58.75 kg）** + `adam_v2_avatar_v1_velfix`（15.87 h，4,566 条），在每个并行 GPU 上按 URA 论文标称规格分布随机化 $K_p, K_d, \tau_{\max}, \dot{q}_{\max} \in [0.7, 1.3]$、armature $\in [0.5, 2.0]$、连杆质量 $\in [0.8, 1.2]$ 并写入 $\kappa_r$（叠加 5% log-normal 容差噪声），同时独立施加不进入 $\kappa_r$ 的隐式 $\xi$（摩擦、质心偏移、零偏、负载、磨损阻尼）。
   - **本体 B（跨本体 + 论文直对）**：**Unitree G1（29 DoF, 33.34 kg）**（复用 `mujoco_menagerie` 的 G1 XML 接入 MJLab/PyTorch，直接读 `lafan34_g1_50hz.npz` 34 条 / 2.19 h 动作），天然形成 **25-DoF (59 kg) ↔ 29-DoF (33 kg)** 跨本体 31-slot 条件训练！
2. **低成本扩容（可选 Phase 1.5，利用现成 MotiForgeAssets + Menagerie）**：
   - 接入 `engineai_pm01`（24 DoF, 41 kg）、`engineai_t800`（25 DoF, 85 kg）以及 Menagerie 的 `unitree_h1`（19 DoF）、`booster_t1`（23 DoF）、`fourier_n1`（23 DoF，可留作**未见本体分钟级适配**测试），使用 `/root/MotiForge` 或轻量关节槽位重定向（从已有 Adam V2/G1 轨迹映射到相似构型）即可在数小时内产出 4–6 本体跨构型数据集。

---

## 6. 工程底座、硬件失配“准真机”基准与 6×4090 算力存储建议

### 6.1 推荐主评测底座与架构定位

| 角色 | 推荐方案 | 核心理由 |
|---|---|---|
| **主评测与适配底座** | **`PartyMimic` (`mjlab` + `mujoco_warp 3.11`, PyTorch 2.9+cu128) + Adam V2 250k 跟踪器** | 1) **100% 无特权 Actor**（87-D 本体 + 65-D 参考，无全局特权泄漏）；2) **直接对应 URA 外部编码器-解码器策略适配场景**（冻结 `enc` 与归一化，适配 `dec`）；3) **单卡 117k env-steps/s**，6 卡同属 PyTorch 栈无缝对接 WAV MoT Transformer；4) **15.87 h 丰富高难舞蹈/敏捷库** + 已验证实机标定 T-N 执行器模型 |
| **次级跨本体/论文对齐底座** | **Unitree G1 29-DoF（MJLab + Menagerie XML，复用 `lafan34_g1_50hz.npz`）** | 1) 与 URA 论文主实验本体（G1 29-DoF）及 8 关节 $3\times K_d$ 磨损协议直接对齐；2) 与 Adam V2 共同验证 WAV 的 31-slot + 722-D $\kappa_r$ 跨本体泛化能力；3) 避免直接依赖 `differential_policies` 的 JAX 特权 Actor |

### 6.2 严格黑盒 Hardware-Mismatch“准真机”目标环境扰动能力矩阵

基于本次 GPU 冒烟已验证的 `mjlab` / `mujoco_warp 3.11` 张量接口，以下所有硬件失配扰动均可**严格隔离在目标仿真器内部**（绝不写入 $\kappa_r$ 或任何观测，构成 100% 黑盒“准真机”目标域）：

| 硬件失配类型 | 物理/真机含义 | MJLab / MJWarp 精确实现接口（已实测） | 推荐“准真机”基准强度（超出预训练 DR） |
|---|---|---|---|
| **1. 关节磨损阻尼** | 减速器/轴承老化粘滞阻力（对齐 URA 论文主仿真基准） | `sim.model.dof_damping[:, dof_ids]`（或等效额外粘滞力矩 $\tau_{\text{wear}} = -\alpha K_d \dot{q}$） | **双腿髋+膝 8 关节额外 $+2 K_d$（总阻尼 $3\times K_d$）**，远超预训练 $[0.65, 1.50]\times$ |
| **2. 关节干摩擦磨损** | 谐波/行星减速器库仑静/动摩擦增大 | `sim.model.dof_frictionloss[:, 6:]`（Adam V2 基准 0.8–2.6 Nm） | 整体或下肢 **`2.0–3.5×`** 放大（如髋膝 $+2.0\text{--}4.0\text{ Nm}$） |
| **3. 电机力矩上限与 T-N 衰减** | 电池欠压 / 电机温升退磁 / 过流降额 | `TorqueSpeedEnvelopeActuator.force_limit` 及 `_fwd_mot_eff` / `_fwd_brk_eff` 标量缩放 | 峰值力矩与包络衰减至 **`0.65–0.75×`**（尤其是髋/膝/踝） |
| **4. 底层 `kp` / `kd` 性能漂移** | 伺服内环增益退化 / 踝并联连杆刚度损失 | `actuator.stiffness`、`actuator.damping` | 全身 `kp` 衰减至 **`0.65–0.75×`** 或踝关节 `kd` 衰减至 **`0.40×`** |
| **5. 执行器通信/控制延迟** | CAN/EtherCAT 抖动与高负载总线延迟 | `TrackingSim` 子步缓冲 `prev_target` / `prev2_target`（扩展至 3 步环形缓冲可支持任意 $0\text{--}12$ 子步即 $0\text{--}60\text{ ms}$） | 固定 **`3–6` 子步（15–30 ms）**（含额外抖动） |
| **6. 机械间隙 / 死区（Backlash）** | 老化关节传动空程与死区滞回 | 在 `TrackingSim.step_core` 的 `target` $\to$ `compute()` 包装层加入位置死区/滞回滤波器（10 行纯 PyTorch GPU 张量算子） | 髋/膝/踝 **`±0.015–0.030 rad`** 死区滞回 |
| **7. 额外负载与质心偏移** | 背包/外挂电池/工具负载/装配重心偏差 | `sim.model.body_mass[:, body_id]`、`sim.model.body_ipos[:, body_id, :]`、`sim.model.body_inertia[:, body_id, :]` | `waistYaw_link` 额外 **`+6–12 kg`** 负载 + 质心偏移 **`(+0.08, +0.05, +0.04) m`**，或单手末端 `+1.5–2.5 kg` |
| **8. 传感器零偏与状态估计噪声** | 编码器零位漂移、IMU 倾角偏置、无定位漂移 | `joint_offset`、`imu_tilt`、`gyro_bias` + URA 论文 `Low (0.05/0.03)` / `High (0.15/0.10)` m/s 速度估计噪声与 `xy/xyz` Reference Forcing | 复合老化包：上述 #1–#7 组合构建 **Suite-A（单因素强磨损 $3\times K_d$）**、**Suite-B（多因素复合老化：磨损 + 力矩0.7× + 20ms延迟 + 死区 + 负载+6kg）** |

### 6.3 6× RTX 4090（48 GB × 6）并行算力分配与存储路径建议

- **存储路径规范**：
  - **代码、配置、审计/评测报告与轻量日志** $\to$ **`s92:/root/URA-repro/`**（保持目录轻量、便于版本管理）。
  - **大体积离线轨迹数据集、重定位缓存、训练 Replay Buffer 与大权重 Checkpoint** $\to$ **`s92:/root/autodl-tmp/URA-repro-data/`**（直挂 NVMe `/dev/nvme0n1p2`，1.9 TB 可用，规避 `/` 分区 overlayfs 写时复制 I/O 放大，且与现有 `/root/autodl-tmp/adam_v2_avatar_v1_velfix` 同盘高速访问）。
- **6× RTX 4090（每卡 48 GB VRAM，足够容纳超大 batch 与长历史）算力分配**：
  1. **Phase 1：WAV 世界-动作-价值模型预训练（多动力学 / 跨本体）**
     - **方案 A（推荐，全 6 卡 DDP 协同仿真+训练）**：6 卡各跑 **1 个独立物理/本体环境配置**（例如 GPU 0–3 跑 Adam V2 不同标称规格簇 + GPU 4–5 跑 Unitree G1 / EngineAI PM01 或 T800，每卡 `N = 2,048–4,096` 并行 MJWarp 环境，单卡显存占用仅 ~10–14 GB/48 GB，合计 **~700k env-steps/s**），同步计算 $k=8$ 开环 WM 损失 + $T=32$ 可微想象 BPTT 策略/Critic 更新（按 URA 论文每卡梯度裁剪 `1.0` 后等权 AllReduce）。因单卡 48 GB 显存充裕，无需像 24 GB 卡那样拆分 actor/wm/critic，通信开销更低；若需进一步提速，可采用 PartyMimic 成熟的异步流水线（2 卡 Actor 采集 + 4 卡 DDP WAV 训练）。
     - 预估数据吞吐：在 6×4090 上 1 小时即可采集 $>1.5\text{B}$ 仿真步（约 **8,300 robot-hours** 的等量步数！），配合 `bf16` + 14.5M 紧凑 WAV Transformer，数小时内即可完成高质量多动力学/跨本体预训练。
  2. **Phase 2：分钟级（4–10 min）黑盒目标适配与大规模消融评测**
     - 单次 4 分钟适配仅需 **1 张 RTX 4090**（收集 12,000 步仅需几秒仿真时间，20 步 WM 校准 + 30 步 $T=32$ 想象更新单轮耗时 **< 30 秒**）。
     - **6 卡并行消融矩阵**：可同时在 GPU 0–5 上并行跑 **6 组对照/消融实验**（如：`Zero-Shot基线`、`URA(WAV校准+想象)`、`Frozen-WM消融`、`Scratch-WM消融`、`无BC锚定/不同数据预算(1/4/10 min)`、`多随机种子 × Suite-A/Suite-B`），将完整复现消融周期压缩至 **1–2 小时内**。

---

## 7. 复现冒烟脚本清单（保留于临时目录）

以下只读验证脚本均存放于 `s92:/root/URA-repro/tmp_audit/`，未对任何既有资产目录产生写入：
- `s92:/root/URA-repro/tmp_audit/smoke_partymimic.py`：在 GPU 0 上加载 `adam_v2` + `ckpt_250000.pt`，验证观测/目标/特权维度、WM 前向、`N=1/64/512/2048` 吞吐及原位物理参数扰动钩子。
- `s92:/root/URA-repro/tmp_audit/smoke_g1_mimic.py`：在 GPU 1 上加载 `g1_mimic_29dof` + `saved_policies/g1_mimic_lafan34_e4096_u4k`，验证 270-D 观测、MJWarp 3.12 `B=64` 吞吐与跟踪误差。
