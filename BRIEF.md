# s92-URA · AstraBrain URA (arXiv:2612.29055) 复现工作区

- **目标**：在 `s92`（6× RTX 4090 48GB，通过 `ssh -S none s92` 访问）复现银河通用机器人 **AstraBrain URA（Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes，`arXiv:2612.29055`）**，验证分钟级（~4 分钟）无特权目标环境交互数据驱动世界模型校准 + 可微想象展开适配，大幅降低高难度舞蹈/敏捷动作在硬件失配（关节磨损、电机性能偏差、负载/延迟变化）下的跟踪误差。
- **远端代码与实验目录**：`s92:/root/URA-repro`（严禁原地破坏 `s92:/root/PartyMimic` 或 `s92:/root/differential_policies`）。
- **s92 既有可复用只读资产**：
  - GPU：6× RTX 4090（48GB × 6），`/root/autodl-tmp` 1.9 TB 可用
  - `/root/PartyMimic` + `/root/PartyMimic/.venv` + 预训练 250k Adam V2 跟踪器 `logs/adam_v2_avatar_v1_k1_s2r_v4_strong_fast_250k_s0`
  - `/root/autodl-tmp/adam_v2_avatar_v1_velfix`（Adam V2 动作库）
  - `/root/differential_policies`（G1 29-DoF MJWarp 可微环境与日志）
  - `/root/MotiForge`、`MotiForgeAssets`（多本体资产）
- **论文与官方页**：
  - arXiv: `https://arxiv.org/abs/2612.29055`（`s92` 可直连下载 TeX 源码与 PDF）
  - Project Page: `https://ura-humanoid.github.io/`（截至 2026-12 官方未开源代码）
- **工作方式**：使用 `/swarm` 多智能体协同推进（论文精解 → 资产/环境摸底 → 算法与硬件失配评测套件实现 → 6 卡训练与 4 分钟适配消融验证）。
