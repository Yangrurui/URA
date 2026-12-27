# URA 优化版复验

工作目录是 s92 上的 `/root/URA-repro/optimization/candidate`。原始实现仍在 `/root/URA-repro`，历史训练和评估资产保留在 `/root/autodl-tmp/URA-repro-data`。本次检查不会修改 PartyMimic、differential_policies、旧验收报告或旧检查点。原目录与候选目录都没有绑定 Git 版本历史，使用文件校验清单来界定版本。

## 交付包与补丁

在包含 `URA-optimized.zip`、`URA-source.patch` 和 `URA-checksums.sha256` 的目录执行以下命令。解压目录包含候选代码、测试、复验命令、报告和选取的原始记录。汇总只需要 Python 标准库。输出的 `summary.json` 必须与打包时相同。文件不含权重、视频、运动库及机器人资产。

```bash
sha256sum -c URA-checksums.sha256
work=$(mktemp -d)
python3 -m zipfile -e URA-optimized.zip "$work"
cd "$work"
sha256sum -c verification/candidate.sha256
cp verification/results/summary.json expected.json
python3 -B verification/summary.py
cmp expected.json verification/results/summary.json
```

仅应用补丁时，先把原始工程中 [原件清单](original.sha256) 的文件复制到**新的空目录**，按清单验证。随后在该副本执行 `git apply --check /path/to/URA-source.patch`，通过后执行 `git apply /path/to/URA-source.patch` 和 `sha256sum -c verification/candidate.sha256`。补丁包含代码和复验程序，统计图、文档和运行数据见 ZIP。历史报告对账还依赖原始的 `RESULTS.md`、`RESULTS_PHASE4.md` 和已有实验数据。

## 环境与入口

实测 s92 使用 Python 3.13、PyTorch 2.9.0+cu128、MuJoCo 3.11.0、MuJoCo Warp 3.11.0、Warp 1.16.0 和 mjlab 1.6.0。只读借用已有虚拟环境。测试依赖另放在 `optimization/tools`，安装版本见 [requirements.txt](requirements.txt)。只有启动已获授权的 GPU 作业时才检查卡和进程，确认空闲后绑定。CPU 计算只核对容器内存和主机内存。运行记录中的卡号仅用于复验时定位日志。

```bash
ssh -S none s92
cd /root/URA-repro/optimization/candidate
src=$PWD
base=/root/URA-repro
out=$(mktemp -d /root/URA-repro/optimization/validation/recheck.XXXXXX)
export PATH="$src/../tools/bin:/root/PartyMimic/.venv/bin:$PATH"
export PYTHONPATH="$src:$src/../tools:/root/PartyMimic/src"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable OMP_NUM_THREADS=2
sha256sum -c verification/candidate.sha256
(cd "$base" && sha256sum -c "$src/verification/original.sha256")
cat /sys/fs/cgroup/memory.{max,current}
free -h
export TORCHINDUCTOR_COMPILE_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nvidia-smi
pgrep -af 'train|torchrun|python'
CUDA_VISIBLE_DEVICES=2 bash verification/verify.sh "$out/check" "$base"
```

[verify.sh](verify.sh) 将属性、故障注入、Z3、签名、命令行配置、机器人注册和 CPU 资产检查分开写入新目录。只跑无资产验证可用下面的命令。Python 环境需有 Torch、NumPy、MuJoCo、Warp、Pillow 和 imageio-ffmpeg。本机也用 Python 3.11 验过 CPU 路径，真正录制 CUDA 图的用例会跳过。CPU 执行 21 种故障注入，GPU 另外执行两个涉及极小梯度的实现替换。两种设备都检查全部 122 项 Z3 命题。

```bash
deps=$(mktemp -d)
uv pip install --python /root/PartyMimic/.venv/bin/python --target "$deps" -r verification/requirements.txt
PATH="/root/PartyMimic/.venv/bin:$PATH" PYTHONPATH="$deps" CUDA_VISIBLE_DEVICES="" \
  bash verification/properties.sh "$deps/results"
```

## 写入新目录的基准

下面各命令从候选源码目录执行，原版通过切换工作目录选择。脚本的输出目录必须是新的，以免混入上一次结果。完整适配以报告中的 `total_wall_s` 计时，从进入适配函数到适配后评测结束，未计进程启动及最后一次文件写入。微基准使用 GPU 同步和热身，控制步一项使用 250 步均值。参考帧一项每组 97 次请求，缓存构建由首次初始化承担。状态差分另列首次调用。

```bash
export CUDA_VISIBLE_DEVICES=2
bash verification/benchmarks.sh "$out/bench" "$src/../validation/n1.pt"
(cd "$base" && SEED=42 bash "$src/verification/run_workload.sh" dance "$out/old")
SEED=42 bash verification/run_workload.sh dance "$out/new"
SEED=42 URA_TAPE_MODE=profile bash verification/run_workload.sh dance "$out/timed"
python verification/compare_model.py "$base" "$src/../validation/n1.pt" > "$out/model.json"
python verification/compare_fk.py "$base" "$src/../validation/n1.pt" > "$out/fk.json"
bash verification/pairs.sh "$out" 48 54
bash verification/mode_smoke.sh "$out/modes"
python verification/compare_control.py "$out/control.json"
python verification/compare_gains.py "$out/gains.json"
(cd "$out" && PYTHONPATH="$base:/root/PartyMimic/src" python "$src/verification/dump_morphologies.py" morphs.pt)
python verification/dump_morphologies.py "$out/morphs.pt" --verify
python verification/compare_clips.py "$out/clips.json"
python verification/target_dynamics.py "$out/physics.json"
```

省略 [benchmarks.sh](benchmarks.sh) 的第二个参数会在新目录采集共享输入。要复核报告中的同一输入，用保存的 `n1.pt` 和 [散列](results/release_v3_bench/inputs.sha256)。旧版标称 12,000 步的微基准输入含 12,234 行、250 个片段，相邻有效转移实际为 11,984 个。每段缺少末状态会损失最后一个标签。完整闭环按 12,000 次目标交互执行。优化版还校验每轮写入的有效转移数。固定窗口的指标和重新采样的指标单独核对。

[run_workload.sh](run_workload.sh) 固定 30k 检查点、磨损环境、同一首舞、两条并行轨迹、六轮，每轮 25 次世界模型与 30 次策略更新。每个种子只比较配置完全相同的一对结果，唯一允许不同的配置字段是输出目录。完整 18 组测试用 42–59。早期 42–47 组用 `paired_old_*` 和 `validated_*`。交叉顺序的 48–59 组用 `block_old_*` 与 `block_new_*`，每对使用同一张卡。修复梯度的版本写入 [第二版数据](results/v2.json)，对应 [代码指纹](results/release_v2_sources.sha256)。完整适配重跑和固定轨迹对照写入 `release_v3_*`。见 [第三版数据](results/v3.json) 与 [文件指纹](results/release_v3_sources.sha256)。后续仅改动 PPO 训练的两处数值计算，专项复验写入 `release_v4_*`。保留修复训练梯度前的 [第一版数据](results/v1.json) 和 [代码指纹](results/v1.sha256)，对应 s92 归档 `optimization/validation/pre_adjoint`。

## 固定轨迹的训练一致性

重新采集涉及接触求解与随机采样，不能拿相同随机种子冒充完全相同的输入。下列命令录下每轮采集数据及随机数生成器状态，再让两版按同一顺序校准。只对可控输入要求逐张量相等。录制和回放时间不参与完整适配计时。

```bash
URA_TAPE_MODE=record URA_TAPE_DIR="$out/tape" bash verification/run_workload.sh dance "$out/record"
export URA_TAPE_MODE=replay URA_TAPE_DIR="$out/tape"
(cd "$base" && bash "$src/verification/run_workload.sh" dance "$out/replay_old")
bash verification/run_workload.sh dance "$out/replay_new"
unset URA_TAPE_MODE URA_TAPE_DIR
python verification/compare_artifacts.py "$out/bench" "$out/replay_old" "$out/replay_new" after
```

复用已录数据时可直接设置 `URA_TAPE_DIR="$src/../validation/rounds_42"` 并从 replay 开始。文件以轮次编号，每轮包含 2,000 次转移。旧权重均来自指定只读本地目录。使用 Torch 完整反序列化时只应传入可信的本地检查点。

第五版在 [第四版](results/release_v4_sources.sha256) 基础上合并策略和价值的反向传播，修正短片段重置与无效评分输入，并复用模型的校准参数顺序和资产路径处理。第五版见 [代码指纹](results/release_v5_sources.sha256) 和远端 `optimization/candidate_v5`。最终版见 [文件指纹](candidate.sha256)。生产代码与第五版的区别只有逐轮日志的标量求和方式。两版分别用 42–59 重新采集并适配，原版的同一组记录用于配对。完整重放用 [六轮原始日志](results/replay_old_42/adapt_report.json) 对比每轮除时长以外的所有字段。

## PPO 精度与时间

在相同的 6 轮交互数据上分离优化器舍入误差与接触求解带来的轨迹变化。对每轮只替换采集调用，保留参考读取、奖励、优势、更新、梯度裁剪及优化器。输出数值以 `history.json` 的 `history` 字段和策略全部张量比较。归档输入目录为 `$src/../validation/v3_ppo_tape`，重放时可复用。若要从头录制和比较，可在空输出目录执行以下命令。

```bash
python verification/ppo_tape.py record "$out/tape_ppo" "$out/ppo_now"
(cd "$out" && PYTHONPATH="$base:/root/PartyMimic/src" python "$src/verification/ppo_tape.py" replay "$out/tape_ppo" "$out/ppo_old")
python verification/ppo_tape.py compare "$out/ppo_old" "$out/ppo_now"
python verification/bench_gae.py "$base" "$out/gae.json"
python scripts/run_baselines.py --mode all --budget_min 4 --out_dir "$out/all"
```

冷启动要加载或编译 Warp 内核。这里采用 s92 现有 Warp 1.16.0。热身后的计时不计一次性编译开销。请从报告字段读取实际预算，兼容历史约定的文件名即使在短预算测试中也包含 `4min`。

## 训练、审计和未见本体

```bash
bash verification/run_workload.sh train "$out/train"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash verification/run_workload.sh ddp "$out/ddp"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 bash verification/run_workload.sh rotate "$out/rotate"
# 历史审计默认使用物理 GPU 4。另行确认该卡可用。
nvidia-smi -i 4
pgrep -af 'train|torchrun|python'
export CUDA_VISIBLE_DEVICES=4 URA_AUDIT5_ROOT="$base"
python tests/run_all_audits.py --json-out "$out/audits.json"
URA_AUDIT6_OUT="$out/audit6.json" python tests/audit_6_phase4.py
ckpt=/root/autodl-tmp/URA-repro-data/phase4/step2_cross66_long/ckpt_6000.pt
python scripts/run_step3_unseen_policy.py --wav_ckpt "$ckpt" --save_dir "$out/n1"
python scripts/run_step3_unseen_policy.py --wav_ckpt "$ckpt" --save_dir "$out/n1_nominal" --nominal_target
python scripts/run_step1_mfppo.py --clip_id dance1_subj2_peak20s --save_dir "$out/ppo"
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl URA_RENDER_DIR="$out/videos" python scripts/render_videos.py
```

* 单卡与六卡测速从更新 30,000 恢复到 30,012。轮换试验运行到 30,008，轮换间隔为 4，切换 48 与 64 个并行环境，每轮触发两次策略更新。另去掉 `--rotate_after_eval` 测绝对更新步轮换。比较采用最后一次日志内的 `elapsed_s`，未计最后一轮评估和写盘。
* N1 默认兼容原来每个环境在首次重置时随机化一次的行为。可选的 `--nominal_target` 在首次重置前就锁定参数。命令行只打包五个测试区间，每段留一个同片速度差分邻帧。直接构造 `UnseenTargetEnv` 时保留原始帧号，可传 `packed=True` 使用局部帧号。
* `URA_CUDA_GRAPHS=0` 可关闭反向传播录图和纯 Torch 读数录图。`URA_VECTOR_CONTROL=0` 使用原有逐电机接口。复验过程中不修改原有模型或冻结策略。模拟器仍按 50 Hz 控制，每次动作执行四个物理子步。
* 旧审计的原件时间戳和受保护文件检查指向原目录，候选执行路径使用当前目录的模块。两组清单独立校验。评测阈值保持原值。数值敏感的复评可能出现失败，原始报告一并保留。
* 本地只含代码、配套报告、日志和小型 JSON。训练权重、动作库、重放输入、基准输出张量与编码视频留在 s92。运行 `python3 verification/summary.py` 可从运行记录重算 [汇总结果](results/summary.json)。查看 [验证范围与反例](INVARIANTS.md) 可了解每组结论的适用边界。

## 独立复评

极端老化和 N1 的重复试验在两张空闲卡上交换执行顺序。每次沿用原检查点和对应的固定种子。下面的卡号对应存档，复跑时可换成当前空卡。老化试验复核 5.4 中有波动的一项，N1 试验只复核 6.4 的两组 N1 检查点。都不覆盖原始审计结论。

```bash
CUDA_VISIBLE_DEVICES=0 bash verification/repeat_audit.sh aged 12 archive "$out"
CUDA_VISIBLE_DEVICES=2 bash verification/repeat_audit.sh aged 12 candidate "$out"
CUDA_VISIBLE_DEVICES=3 bash verification/repeat_audit.sh n1 6 archive "$out"
CUDA_VISIBLE_DEVICES=5 bash verification/repeat_audit.sh n1 6 candidate "$out"
CUDA_VISIBLE_DEVICES=2 python verification/fixed_eval.py "$src/../validation" "$out/fixed.json" \
  original_train release_v2_train original_ddp release_v2_ddp
```

最后一条命令从已归档的六轮 Adam V2 记录和 N1 回放中各抽 2,048 个 32 步窗口，允许重复。一次生成，在相同设备上依次送入原始 30k 和四个短续训模型。每种机器人只有一批窗口，这项检查衡量固定输入上的预测误差。文件 `tests/audit*_results.json` 属于历史资料，本轮结果见 [第 1–5 组](results/release_v6_audits.json) 与 [第 6 组](results/release_v6_6.json)。

6.4 的极端老化留出门槛单独复核 24 次。每次十个动作，先将完播率和跌倒率四舍五入到两位，完播率至少 88%，跌倒率不超过 20%。以下命令演示一张卡上的四对。存档在偶数卡上先跑原版，奇数卡上把 `archive` 改成 `candidate`，两版各自使用相同权重和种子。该复核不能代替 6.4 的其他项目。

```bash
CUDA_VISIBLE_DEVICES=0 URA_REPEAT_SUITE=held_out bash verification/repeat_audit.sh aged 4 archive "$out"
```

冻结版本的 [文件指纹](results/release_v4_sources.sha256) 对应 s92 上的 `/root/URA-repro/optimization/candidate_v4`。这批留出动作实验在该版本仍位于 `candidate` 时运行。独立复验使用相同 6k 权重和十个动作，不允许更换训练数据或按结果调参。复验可按以下步骤在每张空闲卡上各运行一次，`g` 为物理卡号。第 1 和第 3 组在偶数卡上先跑原版，第 2 和第 4 组反过来，奇数卡使用相反次序。每版共 6 × 4 × 4 次。原始 24 次、这批 96 次和审计结果分开记录。

```bash
v4="$src/../candidate_v4"
export CUDA_VISIBLE_DEVICES="$g" URA_REPEAT_SUITE=held_out URA_CUDA_GRAPHS=1 URA_VECTOR_CONTROL=1
for b in 0 1 2 3; do
  first=archive
  if (( (g+b)%2 )); then first=candidate; fi
  mkdir -p "$out/card_$g/block_$b"
  bash "$v4/verification/repeat_audit.sh" aged 4 "$first" "$out/card_$g/block_$b"
done
PYTHONPATH="$v4:/root/PartyMimic/src" python "$v4/verification/compare_aged.py" "$base" "$out/shared_$g.json"
```

三组开关对照也用冻结版本。每张卡依次运行三种配置，每种四次，六张卡正好覆盖三种配置的六种排列。把 `URA_VECTOR_CONTROL` 和 `URA_CUDA_GRAPHS` 依次设成 0 和 0、1 和 0、0 和 1，结果文件分别用 `strict`、`vector`、`graph` 标识。每组单独执行 `PYTHONPATH="$v4:/root/PartyMimic/src" python "$v4/verification/check_aged.py" "$out/release_v4_holdout_${label}_$g.json" --repeats 4`。每卡具体次序见 [示例日志](results/release_v4_ablate_0.log) 及同目录其他五份编号日志。

## 短片段及资产生成

短预算的 N1 复验在同一进程采集 240 个目标交互转移，随后从同一份 6k 检查点出发各运行三次校准及三次策略更新。两次运行的差别仅为是否额外计算长度较短的诊断窗口。要求诊断前后 CPU 和 GPU 随机状态相等，最终 163 个张量相等。没有可用窗口的指标在 JSON 中为 `null`。

```bash
CUDA_VISIBLE_DEVICES=2 python verification/short_replay.py "$ckpt" "$out/short.json"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
(cd "$out" && PYTHONPATH="$base:$PYTHONPATH" python "$src/verification/rebuild_zoo.py" original)
(cd "$out" && python "$src/verification/rebuild_zoo.py" candidate)
python verification/rebuild_zoo.py "$out/original" "$out/candidate" > "$out/zoo_diff.json"
```

两个新目录分别容纳重建输出。模型文件按名称做 SHA-256，清单替换输出根目录后按键排序。对字节不同的 XML 再比较编译成的 MuJoCo 二进制模型。清单中的两个原生模型只读复用。两版通过各自的注册表逐个编译 68 个模型，对每个模型测 16 个姿态及 100 步 PD 跟踪。复验结束后按需重新设置 `CUDA_VISIBLE_DEVICES`。

## 六卡相同训练输入复验

这项复验在原版的每次窗口抽样后记录各卡的输入与随机状态，再在候选版的相同位置重放。两版原有的模型前向、反传、梯度同步与优化器都继续执行。每个进程独立写入自己的目录。训练和评测批次都重放，防止只固定验证集后混入训练分布差异。读写轨迹的时间不进入速度比较。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 URA_PRETRAIN_TAPE_DIR="$out/ddp_draws"
(cd "$base" && URA_PRETRAIN_TAPE_MODE=record bash "$src/verification/run_workload.sh" ddp "$out/batches_old")
URA_PRETRAIN_TAPE_MODE=replay bash verification/run_workload.sh ddp "$out/batches_new"
python verification/compare_training.py "$out/batches_old" "$out/batches_new" > "$out/comparison.json"
unset URA_PRETRAIN_TAPE_DIR
```

执行 `compare_training.py` 时，任一张量数值不同或日志字段除时间外有差异都会返回非零退出码。保留输出 JSON 以便审查。归档位置为 `optimization/validation/ddp_draws`、`release_batches_old` 和 `release_v2_batches_new`。


## 覆盖率的范围

插桩仅用于找漏测分支。单独使用 Coverage.py 7.18.1，`--branch --parallel-mode --source="$src/ura,$src/scripts"`，各命令使用同一个空目录下的 `COVERAGE_FILE`。在命令前以 `python -m coverage run` 加入以上参数。归档在 `release_v6_coverage/`，合并后从源码根目录运行 `python -m coverage report` 和 `python -m coverage json`。使用已合并的数据时无需重新合并。

* CPU 三个进程分别做接口配置、CPU 资产验收和隔离重建。
* GPU 十个进程分别运行属性测试、短轨迹 N1 重放、G1 单体六次更新、195 步采集、195 步两轮适配、300 步单轮 PPO、240 步 N1 适配、TALOS 预训练与随机模型校准、1 和 3 号视频及全套四分钟基线。报告中 `_gae.py` 的 Warp 内核经过编译后在 GPU 上执行，Python 跟踪器不会记录设备上的每一行。
* 未把其他全程测速、多卡训练和未插桩审计累计到覆盖率里。原始第二版的 [短预算失败样本](results/release_v2_coverage/unseen/step3_report.json) 含非标准的 `NaN`，复现时使用 [修复后的 JSON](results/release_v6_coverage/unseen/step3_report.json)。
