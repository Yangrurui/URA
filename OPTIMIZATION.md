# URA 适配优化与回归验证

2026-12-27 · s92 · RTX 4090 48 GB · 模拟硬件失配

**四分钟预算的完整适配提速 7.67 倍，生产源码净减 19.40%。** 整体提速 100 倍和代码减半两个目标均未达到。包含新增的测试和复验工具后，Python 和 Shell 总行数上升。**最终历史审计通过 29/29。第四版在极端老化下的重复试验中仍有失败，尚不能保证无回归。** 这次保留原版作为默认入口。候选版位于 s92 的 `/root/URA-repro/optimization/candidate`，没有替换原训练入口、检查点或验收结果。

[交互图](verification/report.html) · [逐种子数据及汇总](verification/results/summary.json) · [复验命令](verification/README.md) · [证明和反例](verification/INVARIANTS.md)

## 1. 完整流程实测

基准使用 30k 的 66 本体 WAV、Adam V2 原跟踪器、`suite_a_worn` 和 `dance1_subj2_peak20s`。种子 42–59 各跑一对。每次使用两个并行环境、六轮、每轮 2,000 个目标控制步、25 次世界模型校准、30 次策略更新。两版配置除输出目录外逐项比较。4 分钟指 12,000 步在 50 Hz 下的交互预算。计时为适配函数入口到适配后评测结束的报告值，不含启动 Python 和最终写盘。加速未依靠减少预算、改变任务或跳过评测。

| 指标 | 原版 | 候选版 |
|---|---:|---:|
| 耗时中位数 | 686.6 s | 89.5 s |
| 零样本 G-MPJPE 中位数 | 143.56 cm | 143.56 cm |
| 适配后 G-MPJPE 中位数 | 42.21 cm | 38.69 cm |
| 适配后局部 MPJPE 中位数 | 4.684 cm | 4.536 cm |
| 各自相对零样本的 G-MPJPE 降幅中位数 | 70.59% | 73.49% |
| 完播且未跌倒 | 18/18 | 18/18 |
| 同时满足最大单点误差门槛 | 0/18 | 0/18 |

* 两组中位耗时之比为 7.67，每对分别相除后取中位数为 7.74，最小和最大为 7.06 与 8.28。两个中位耗时相差 597.1 秒。要达到整体 100 倍，相同流程需要缩短到 6.87 秒。在同样的双环境和六轮更新设置下，单独采集的耗时就超过这个目标。
* 候选版在 8/18 组的 G-MPJPE 更低。退步最大的是种子 43，从 29.41 升至 73.30 cm。逐对减去原版数值后取中位数为 +4.64 cm。配对平均差为 -0.56 cm，95% 自助法区间 [-11.79, +10.60] cm。局部 MPJPE 平均差为 -0.044 cm，区间 [-0.220, +0.139] cm。使用固定随机种子 92，按配对有放回抽样 20,000 次。数据仅涉及一个舞段，不足以断言非劣或泛化能力。
* [严格成功](ura/bench/metrics.py) 同时要求无跌倒、完播、全程最大位置误差不超过 0.5 倍本体长度尺度。本次两版都没有达到该门槛。平均误差和是否完播都无法替代这个条件。
* 第五版同样跑了 18 组，耗时中位数 90.02 秒，适配后 G-MPJPE 中位数 43.61 cm。第五版和最终版的训练计算相同，独立采集产生的偏差不能归因于日志求和方式。
* 早期六组的 G-MPJPE 中位数从 31.15 升到 36.87 cm，因而扩大了样本。随后十二组在同卡上交替先后次序，早期候选版从 684.36 秒降至 92.96 秒。修复训练梯度后的一次 [中间复验](verification/results/v2.json) 测得 7.45 倍。最终数据统一用冻结版本重跑全部 18 组，复用未改动的原版记录。早期运行、交叉顺序试验和最终版本分列在汇总中，没有把同一个种子的多轮结果算作独立样本。

### 还有多少时间花在各步骤上

第二版另跑三次同步分段计时，未计入上面的 18 对样本。见种子 [42](verification/results/release_v2_profile_42/stages.json)、[43](verification/results/release_v2_profile_43/stages.json)、[44](verification/results/release_v2_profile_44/stages.json)。每次各阶段前后都强制 GPU 同步，然后汇总该次各阶段的总耗时。各阶段中位数如下。

| 策略和价值更新 | 目标交互采集 | 前后跟踪评测 | 世界模型校准 | 世界模型诊断 |
|---:|---:|---:|---:|---:|
| 49.51 s | 17.49 s | 9.02 s | 7.45 s | 3.68 s |

[最终版单独计时](verification/results/release_v6_profile_42/stages.json) 使用种子 42，表中五列依次为 46.31、17.69、8.95、7.48、3.43 秒。两版的分段样本数不同。还有初始化、权重加载等未归入上述阶段。如果把策略和价值更新完全去掉，其余部分仍大幅超过 6.87 秒。这个分解针对当前实现和批量配置，不能用于证明其他算法的速度下限。

## 2. 哪些步骤超过了 100 倍

[同步计时记录](verification/results/release_v3_bench/) 使用同型号设备、相同权重和输入。下表是独立测量，不能相乘或用于推断整条流程的提速。

| 操作 | 原版 ms | 候选版 ms | 比值 |
|---|---:|---:|---:|
| 差分统计，首次调用含打包 | 447.854 | 124.964 | 3.58× |
| 差分统计，已有缓存 | 294.441 | 1.404 | 209.78× |
| 已加载参考序列，97 次读取 | 752.080 | 2.638 | 285.05× |
| GAE，3,000 步 | 240.070 | 0.1333 | 1,800.35× |
| GAE，12,000 步 | 951.427 | 0.1550 | 6,136.27× |
| 世界模型采样，128 × 32 | 4.033 | 0.381 | 10.58× |
| 想象起点采样，32 条 | 1.716 | 0.205 | 8.36× |
| 正向运动学，4,096 帧 | 7.318 | 3.337 | 2.19× |
| 策略与模拟器，250 个控制步的单步均值 | 13.258 | 2.563 | 5.17× |
| WAV 动作推理，批量 16 | 4.878 | 4.413 | 1.11× |
| 开环评测，128 × 32 | 327.705 | 291.505 | 1.12× |

[回放缓存](ura/adapt/ura_adapt.py) 按片段收集、一次拼接，差分时排除片段边界。缓存重建和首次调用计入完整流程。[参考帧](ura/reference.py) 复用固定张量和窗口。[GAE 的 GPU 实现](ura/bench/_gae.py) 让各片段从尾部独立反向计算，片段内保留原始 FP32 顺序并关闭乘加融合。两种长度的[同步微基准](verification/results/release_v4_gae.json)均与原循环逐值相等。上述 GAE 计时已预热，不含 Warp 编译和初始化，不能用于估算第一次调用成本。该步骤只作用于 PPO。

### PPO 的数值回归

把同一批 12,000 步数据和每轮随机状态交给两版 PPO。早期并行求和的 GAE 误差只有 2.86×10⁻⁶，但 [训练六轮后](verification/results/release_v3_ppo_diff.json) 有 10/26 个策略张量不同，最大绝对差 0.00242。只恢复求和顺序时仍有 [10 个张量不同](verification/results/ppo_probe_diff.json)。PPO 奖励中的参考姿态也要按原来的整轮批量重新计算。两处调整后，[策略 26/26 个张量](verification/results/release_v4_ppo_diff.json)、[原始训练日志](verification/results/release_v3_ppo_archive/history.json)和[重放训练日志](verification/results/release_v4_ppo_replay/history.json)中的六轮数值均一致。

单舞 PPO 独立采集的总耗时从 [192.40 秒](verification/results/ppo_original/mfppo_report.json) 降至 [44.32 秒](verification/results/release_v4_ppo/mfppo_report.json)，两版都在完成 7.01% 时跌倒，存活段 G-MPJPE 从 40.07 升至 50.57 cm。另用 [完整基线脚本](scripts/run_baselines.py) 运行四组 PPO，每组四轮、12,000 次交互。下表抽出 5 个高难舞段的平均指标。左侧为 [历史记录](verification/results/release_original_baselines.json)，右侧为 [第四版实测](verification/results/release_v4_baselines/baselines_full_report.json)。种子均为 0，交互轨迹未锁定。

| 场景和策略 | 完播率 | 跌倒率 | G-MPJPE，cm |
|---|---:|---:|---:|
| 磨损，通用 | 100.00% → 86.05% | 0% → 20% | 135.84 → 85.36 |
| 磨损，舞蹈专项 | 27.04% → 10.69% | 100% → 100% | 76.91 → 41.81 |
| 老化，通用 | 16.15% → 21.09% | 100% → 100% | 47.44 → 54.23 |
| 老化，舞蹈专项 | 11.69% → 17.72% | 100% → 100% | 42.03 → 64.96 |

跌倒后不再累积跟踪误差。磨损专项虽然平均误差较低，但存活时间更短。这组结果不支持把 PPO 当作精度无损的替代品。

[控制器](ura/actuators.py) 在应用失配后生成电机参数表，借用只读 PartyMimic 的内部快速接口，当前环境下核验了数值，未来接口变化仍是兼容风险。[CUDA 图](ura/graph.py) 在固定形状下重放读数和反向传播，保留实时物理步、采样、梯度检查及优化器更新。低噪声、高噪声和有状态传感器不录制读数图。可分别设置 `URA_VECTOR_CONTROL=0` 和 `URA_CUDA_GRAPHS=0` 关闭。

## 3. 数值一致性和历史审计波动

* [固定轨迹重放](verification/results/release_v6_all_match.json) 使用相同六轮输入和随机状态，严格逐项比较了 WAV 的 163 个权重及缓冲张量和 PartyMimic 的 26 个策略张量，全部相等。固定评测窗口的指标相等。重新采样会纳入旧版漏掉的七个恰好 33 行的片段，指标可能改变。微基准原始输入只有 11,984 个有效转移，完整闭环仍按 12,000 个动作计量。
* 策略和价值头各有自己的参数。价值头的特征和 TD 目标在策略更新前已与计算图分离。将两个反向传播录入同一张图，仍分别裁剪梯度并按原顺序更新优化器。[第五版](verification/results/release_v5_replay/adapt_report.json) 的权重与原版相同，但用 GPU 的 FP32 均值记录训练日志，六轮中有 9 个字段与原记录有差异，最大约 0.00035。现在将每轮的标量一次复制回主机，再按原来的 Python 顺序相加。[原版](verification/results/replay_old_42/adapt_report.json) 与 [最终版](verification/results/release_v6_replay/adapt_report.json) 的每轮日志除了时间全部一致。
* [逐步控制检查](verification/results/release_v2_control.json) 覆盖标称、磨损、老化三种环境，480,000 个力矩值和前后观测快照一致。[重新抽取增益](verification/results/release_v2_gains.json) 后六套参数的 76,800 个力矩值也完全相等。N1 和 TALOS 各 2,500 帧、13 个字段的 [GPU 切片](verification/results/release_v2_clips.json) 都与全量相等，[CPU 切片](verification/results/release_v2_clip_cpu.json) 最大绝对差 2.98×10⁻⁸。参考张量由 394,406 帧缩到 2,505 帧，包括五个速度差分邻帧。
* 最终版的 [历史审计 1–5](verification/results/release_v6_audits.json) 通过 24 项，[第 6 组](verification/results/release_v6_6.json) 通过 5 项。6.4 的极端老化留出动作跌倒率 10%，平均完播率 90.92%。5.4 中极端老化通用策略在高难舞的完播率 58.9%，局部 MPJPE 为 7.31 cm。最终版第一次带齐历史资料执行这两份脚本，使用原门槛。完整记录包含所有此前失败。
* 第五版初测时，隔离目录没有包含历史报告，[5.3](verification/results/release_v5_audits.json) 和 [6.3](verification/results/release_v5_6.json) 各因找不到文件失败。把原件以相同内容复制到该次测试目录后，分别复查了 [14 个适配指标、未见本体和基线](verification/results/release_v5_report_check.json) 以及 [309 个表内数值](verification/results/release_v5_phase4_report_check.json)。两项均通过。
* 第四版的 [原审计 1–5](verification/results/release_v4_audits.json) 通过 24 项，[审计 6](verification/results/release_v4_6.json) 通过 4 项、失败 1 项。6.4 里 6k 通用策略在极端老化环境的 10 个留出动作有 3 个跌倒，平均完播率 86.65%。原门槛为跌倒率不超过 20%，平均完播率至少 88%。[上一轮 6.4](verification/results/release_v3_6.json) 曾通过，没有用它覆盖第四版失败。5.4 的极端老化通用策略在高难舞上的完播率为 62.8%，局部 MPJPE 为 6.70 cm，存档为 54.4% 和 7.33 cm。[修复梯度前的 5.4](verification/results/release_audits.json) 曾因完播率为 65.6% 而失败，即使数值更高也超过双向 10 个百分点的容差。没有放宽验收标准。
* [重复试验](verification/results/v2.json) 固定旧权重和种子，在两张卡对调执行顺序。5.4 中这一场景原版 24 次通过 18 次，完播率范围 54.39%–65.24%，候选版通过 17 次，范围 54.36%–65.87%。另测 6.4 的 N1 两个固定检查点。适配后成功率达到 80% 的次数分别为 8/12 和 11/12，余下各次为 60%。早期候选版的 [6.4 失败记录](verification/results/latest_6.json) 也保留。两版都存在波动，无法排除候选版对分布的影响。

* [WAV 差分](verification/results/release_v3_model.json) 使用 Adam V2 和 N1 的形态描述及同一份固定输入，FP32 和 BF16 的动作、上下文、状态增量、1、8、32 步预测及观测梯度最大差均为 0。[运动学差分](verification/results/release_v3_fk.json) 中，两种本体的逐帧结果与梯度都相等。把 32 帧合成批次会有舍入差异，最大梯度差约 7.32×10⁻⁴，原版批量计算也有相同的最大差异。

### 极端老化下的留出动作

冻结 [第四版源码](verification/results/release_v4_sources.sha256)，使用 6k 通用策略原权重、种子 0 和相同的十个动作。每次只判定 6.4 中的留出动作门槛。两版各在每张卡跑四次，交换先后次序。随后在不改权重、动作、阈值或代码的条件下，另取四组交叉复验，共 96 次。每组都有三张卡先跑原版，另外三张先跑候选版。[逐次记录](verification/results/release_v4_confirm/) 与 [汇总](verification/results/summary.json) 分开保留。重复同一套动作不会增加独立的机器人或动作样本数。

| 批次 | 版本 | 通过次数 | 平均跌倒率 | 最低完播率 | 完播率中位数 | Aeroplane 跌倒次数 |
|---|---|---:|---:|---:|---:|---:|
| 初测 | 原版 | 24/24 | 10.83% | 90.58% | 90.92% | 2 |
| 初测 | 第四版 | 23/24 | 14.58% | 90.24% | 90.92% | 10 |
| 确认 | 原版 | 96/96 | 11.875% | 89.70% | 90.92% | 17 |
| 确认 | 第四版 | 95/96 | 11.875% | 87.38% | 90.92% | 14 |

确认批次里，第四版的[一次失败](verification/results/release_v4_confirm/card_2/block_0/release_v4_holdout_candidate_2.json)发生在第 4 次运行。该次有两个动作跌倒，平均完播率低于门槛。首批的 Aeroplane 跌倒率差异没有重现。两版每次都会在 `ho_lafan_walk3_a` 跌倒。单看均值会忽略这些失败。

* 另外 72 次开关对照中，两项加速全关、只开向量化电机、只开 CUDA 图时的平均跌倒率依次为 12.08%、12.08%、12.50%，每项均通过 24/24。三种配置的六种运行次序各分配一张卡。这不能排除两者同时启用的交互效应。
* [共用物理轨迹](verification/compare_aged.py) 时，第四版推进仿真，原版用同一批状态独立计算动作历史、延迟、回差、终止和读数。逐物理步另用原电机实现计算对应力矩。[999 个控制步](verification/results/release_v4_shadow.json) 中，3,996 个物理步、999,000 个力矩值、策略动作、观测及跌倒标记均无不一致。这个实验只检查相同物理输入下的计算。独立启动两次仿真仍会出现不同接触轨迹，未证明其分布等价。

### 未见本体实验条件

[动力学检查](verification/results/release_v2_physics.json) 显示，N1 旧版在首次重置后才锁定目标，保留了第一次抽到的扰动。实测单刚体质量与标称最大相差 0.434 kg，质心分量最大相差 5.08 cm。为保持历史可比性保留旧默认值，新增 `--nominal_target` 在首次重置前锁定，五种抽查字段均还原标称值。这些字段仅供复验进程检查。

| 相同 6k 权重，每组 5 个动作 | 零样本 | 4 分钟 | 10 分钟 |
|---|---:|---:|---:|
| [历史条件](verification/results/release_v2_legacy/step3_report.json) 的成功率 | 80% | 80% | 80% |
| 历史条件的 G-MPJPE | 15.67 cm | 12.96 cm | 11.55 cm |
| [标称条件](verification/results/release_v2_nominal/step3_report.json) 的成功率 | 80% | 80% | 80% |
| 标称条件的 G-MPJPE | 16.01 cm | 12.58 cm | 11.46 cm |

两个条件各跑一次完整适配，最终平均完播率为 83.25% 和 98.48%。一个动作就占 20 个成功率百分点，不能把条件间的差值归因于模型改进。之前一次 [历史条件](verification/results/release_legacy/step3_report.json) 和 [标称条件](verification/results/release_nominal/step3_report.json) 的 10 分钟成功率分别为 80% 和 100%，这种差异在最终复验中没有重现。

### 短预算诊断

[修复前的短程日志](verification/results/release_v2_cover_unseen.log) 中，N1 的 240 步分给十个并行环境，最长只有 24 步。32 步预测无法评分，旧代码连 8 步也不评，输出了非标准 JSON 的 `NaN`。第三版的 [短程报告](verification/results/release_v3_short/step3_report.json) 记录 8 步 NSE 从 0.22817 降到 0.14547，32 步为 `null`。独立采集的两份训练输入在零样本评测时已经不同，只有 19/163 个张量相同。最终版再用 [同一批 240 步转移](verification/results/release_v6_coverage/short_match.json) 开关短程诊断，CPU 和 CUDA 随机状态均保持，更新后 163/163 个张量相等。真实测试仍有后端限制，MuJoCo Warp 报告 N1 的部分圆柱接触组合仅支持单接触点。

## 4. 续训检查

这次从已有的 30k 权重恢复，未重做 30k 全程训练。单卡与六卡各运行 12 次更新。表中时间是最后一次训练日志的 `elapsed_s`，不含最后的评测和存盘。原始训练日志中的 NSE 用当时抽到的窗口计算。另在 Adam V2 和 N1 上各固定 2,048 个长度为 32 的窗口，用相同代码、相同输入复评所有权重。NSE 越小越好。

| 运行 | 训练计时 | 训练日志 NSE₃₂ | 固定 Adam NSE₃₂ | 固定 N1 NSE₃₂ |
|---|---:|---:|---:|---:|
| 30k 起点 | — | — | 0.39446 | 0.33621 |
| 原版单卡 | 43.9 s | 0.15399 | 0.38671 | 0.32716 |
| 候选版单卡 | 19.2 s | 0.13994 | 0.38638 | 0.32290 |
| 原版六卡 | 47.8 s | 0.14162 | 0.35715 | 0.33595 |
| 候选版六卡 | 24.0 s | 0.15585 | 0.35975 | 0.33788 |

[复评记录](verification/results/release_v2_fixed.json) 显示，六卡候选版对 Adam 的固定窗口 NSE₃₂ 高了 0.00261，对 N1 高了 0.00193。单卡两项都略低。两次额外的 8 步六卡轮换试验分别在第 30,005 步和第 30,004、30,008 步切换本体，涵盖 12 和 17 个不同的训练本体。上述短训没有非有限梯度跳过，不能由此推断长期收敛速度或 66 本体的整体精度。见 [六卡日志](verification/results/release_v2_batches.log)。

### 训练输入也完全相同时

单独对齐评测窗口，训练过程仍可能抽到不同的数据。为定位差异，我在原训练器的六个进程分别录下 38 批输入、对应的 CPU 和 CUDA 随机状态，再交给候选版。共 228 批，含训练和评测样本。两版都执行世界模型更新、32 步可微展开、动作及价值更新和梯度同步。记录和重放耗时不计入测速。

[第一次比较](verification/results/release_training_diff.json) 出现 60/163 个张量不一致，最大绝对差约 1.39×10⁻⁴。检查发现三处对数值有影响的改动。预训练的价值网络需要沿时间合并批次。历史帧读取需要保留原先索引操作的反向传播。单射关节映射用通用累加操作反传时，本机 CUDA 后端会丢掉极小的 FP32 梯度。恢复各自的计算顺序后，仍可批量计算关节旋转。[最终六卡重放](verification/results/release_v2_training_diff.json) 的 163 个张量逐项相等，12 步日志除时间外的字段全部一致。该结论只覆盖这次重放。

## 5. 源码精简和兼容性

[代码统计](verification/results/size.json) 按非生成的 Python 和 Shell 文件计算物理行，包括注释和空行。HTML 图、日志、模型、数据与 Markdown 文档未计入。删除与新增由逐文件差分计算。

| 范围 | 原版行数 | 最终行数 | 净变化 |
|---|---:|---:|---:|
| 生产代码 `ura/`、`scripts/` | 13,202 | 10,641 | −2,561 |
| 测试和审计 | 3,210 | 4,559 | +1,349 |
| 新增复验工具 | 0 | 2,937 | +2,937 |
| 合计 | 16,412 | 18,137 | +1,725 |

生产代码删除 5,492 行，新增 2,931 行。主要合并了 [采集](ura/adapt/collection.py)、[评测](ura/bench/evaluation.py)、[开环预测](ura/model/rollout.py)、[想象展开](ura/model/imagination.py)、配置解析及机器人注册的重复实现。未见本体脚本从 686 行缩至 320 行，机器人注册表从 439 行缩至 202 行。共享模块也计入总数。保留各本体配置、控制分支和原验收测试，生产代码净减 19.40%，全部 Python 和 Shell 源码净增 10.51%。

[按语法树比较](verification/size.py) 生产目录中跨至少 5 个物理行的非导入 Python 语句。忽略位置与注释，保留标识符、字面量及语句顺序。完全重复的语句从 29 组降到 0 组。统计允许嵌套，不把这些组的行数相加。这种方法无法识别改了变量名、换了语句顺序或语义近似的实现。

两帧片段即使偏移为零，原先的结束帧减二也会落在片段前面。现在[先截断相对偏移](ura/reference.py)再相加。评分时[要求存活标记从第一帧起连续](ura/bench/metrics.py)，拒绝无有效关节的输入，避免断开的轨迹被判成完播及空集合均值变成 NaN。

* [接口检查](verification/results/release_v6_properties/signatures.json) 比较显式定义或导出的 365 个公开函数、方法、构造器和属性，未发现删除或参数变化。不保障以前碰巧通过模块导入的第三方名字仍可用。[配置及资产检查](verification/results/release_v6_properties/contracts.json) 覆盖七组 CLI 参数、六套动作、一共 23 组商用配置和 68 个本体。[标称和随机化描述符](verification/results/release_v2_morphs.log) 各 68 个，每个的 24 个字段都与原版相等。[CPU 资产检查](verification/results/release_v6_properties/zoo.log) 四项通过。
* [六种训练分支](verification/results/release_v6_modes.log) 分别以 195 步运行，验证预算、更新次数及权重有限性。第二版的[四段渲染](verification/results/release_v2_render.log) 和最终版重跑的[两段视频](verification/results/release_v6_coverage/decode.log) 均用 FFmpeg 完整解码。
* [隔离生成](verification/results/release_v6_zoo_diff.json) 区分 2 个直接复用的原生 XML、21 个重新导出的商用模型和 45 个程序生成的模型。两版的 68 项模型注册记录及分组一致。64 个 XML 完全相同，另 4 个 XML 文本有差异，编译后的 MuJoCo 二进制模型散列相同。两版均通过全部 68 个模型的编译、姿态和 100 步 PD 测试，见 [原版](verification/results/release_v3_zoo_archive/report.json) 和 [最终版](verification/results/release_v6_zoo_candidate/report.json)。原版目录还多出一个未通过站立测试的 XML。现在先验证草稿再替换，失败保留旧文件。
* 有意修复了末状态漏记、最短合法窗口被排除、关节中心及关节零位、跨卡方差遗漏、非有限梯度同步、续训末次轮换及单舞模式的默认行为克隆系数。显式传入的 `--alpha_bc` 保持优先，完整对照两版都显式传 1。新标称目标选项默认关闭。
* [第二版](verification/results/release_v2_sources.sha256) 做了续训、分段计时、重复波动、整段 N1 适配和四段视频。[第三版](verification/results/release_v3_sources.sha256) 修复了模型导出和短诊断窗口，重跑了 18 组完整适配、微基准和六轮固定重放。第四版修改 PPO 训练和优势函数。第五版加入联合反向计算和输入边界检查。最终版保持第五版训练逻辑，修正日志均值，并重新执行 18 对适配的候选侧、六轮重放、属性、资产和历史验收。
* GPU 验收和完整流程使用[这份清单](verification/results/release_v6_sources.sha256)。交付前将 [审计日志](tests/common.py) 的一处 f-string 内层双引号换成单引号，消除旧版的 Python 3.11 解析错误。[本机 3.12](verification/results/release_v6_syntax_312.json) 和 [s92 的 3.13](verification/results/release_v6_syntax_313.json) 均确认包含位置信息的语法树和编译代码对象与验收时相等。生产代码未改。90 个 Python 文件在 3.11、3.12 和 3.13 上均能解析。
* [原件清单](verification/original.sha256) 共 43 个源文件，[候选清单](verification/candidate.sha256) 共 62 个。清单覆盖生产代码与测试。远端源目录没有 Git 提交历史。两个业务仓库仅作只读依赖。新检查点、运行日志、重放和渲染都保存在 s92 的 `/root/URA-repro/optimization/validation/`。候选目录和原目录并存。

## 6. 缺陷回归与形式验证

* GPU 新增测试套件 [52 项通过](verification/results/release_v6_properties/properties.log)，其中 49 项参数生成属性共 2,046 个通过样本。[解压后的 CPU 测试](verification/results/release_v6_cpu/properties.log) 51 项通过，一项 CUDA 图测试跳过。依据可查的验收和交接记录拆出 8 类历史故障，连同本次发现和优化过程中引入的 15 类错误，一起进行 [故障注入](verification/results/release_v6_properties/mutations.json)。23 个错误实现都找到了触发输入，恢复实现后相同输入通过。[CPU 故障注入](verification/results/release_v6_cpu/mutations.json) 复现 21 项，公共项的触发输入完全一致。另两项只在 CUDA 设备上注入，分别改变历史帧索引和铰链映射的梯度。没有足够的版本历史证明所有过去修过的问题都已覆盖。
* [不变量清单](verification/INVARIANTS.md) 按索引、预算、几何、数值、数据所有权、调度和多卡协议分类。[Z3 记录](verification/results/release_v6_properties/proofs.json) 中 122 组前提均可满足。[本机重做](verification/results/release_v6_cpu/proofs.json)的判定和有限枚举与 s92 一致。86 项在给定模型下成立，36 项存在反例，含历史版本与过强假设。例如一个片段有 L 帧时只能执行 L−1 个有效转移。5 步独立取整分给 3 轮会执行 6 步。各卡内部方差为零时，总体方差仍可为正。
* [Coverage.py 分支报告](verification/results/release_v6_coverage/coverage.json) 只合并使用插桩的 13 个进程，生产目录 5,354 条可执行语句覆盖 4,919 条（91.88%），1,124 个分支出口覆盖 883 个（78.56%），二者合计 89.56%。[逐文件表](verification/results/release_v6_coverage/report.log) 包含 435 条未覆盖语句及 241 个未覆盖的分支出口。Warp 编译的设备内核运行不计为 Python 行覆盖。所有速度结论均用未插桩运行，另有多卡测试未计入覆盖率。
* 另穷举五类参数角色之间的 1,024 种开关切换、七组注意力的依赖闭包、52 种延迟与物理子步组合。上述证明没有覆盖任意 Python 路径、设备、输入分布、所有数值后端或真实硬件。当前证据支持在保留原版的情况下进行模拟复验。
