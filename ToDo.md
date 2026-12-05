# 待办事项（ToDo.md）

## 1. 待决策：动作 D（一阶段冻结门控与 `U_pose0`）救还是不救

> 背景：实验 #6（`pcm5_ground_s1/s2_gpu2_s0`，见 [Result.md](Result.md) 第 10 节）已证伪原版动作 D（`--fuse_frozen_weight 4.0 --s0_use_xi true`），当前已从 `PRESETS['PCM5']` 中撤回默认值（改回 `fuse_frozen_weight=1.0, s0_use_xi=False`，保留 CLI 开关用于消融）。

### 1.1 D1：冻结帧平移门控（`pi_trans_frozen`）
- **当前状态**：`PCM4` 一阶段 `pi_trans_frozen = 0.694`、`m3_occlusion01 full = 23.89%`；原版 `--fuse_frozen_weight 4.0` 触发优化捷径（直接压低全局 `beta_trans: -1.32 → -1.88` 削弱所有正常帧增益 `k_trans`，反将门控拉至常开 `0.989`），拖垮主干 3~4.5 个点。
- **如果决定要救（推荐方案 — `L_gain / L_gate` 梯度解耦）**：
  - 将 `crvio/pcm_losses.py` 中的 `L_fuse` 拆分为两项自监督损失，堵死“压全局 $k$ 代替关 $\pi$”的捷径：
    1. `L_gain`：只在 `正常帧 + 无纹理帧` 上计算，$\pi$ 做 `.detach()`，**只更新 $(\alpha, \beta)$**；
    2. `L_gate`：在 `正常帧 + 运动冻结帧` 上按 `1:1` 或 `1:2` 计算，$k$ 做 `.detach()`，**只更新 $(a, c)$**。
  - 验收方式：先写合成单元测试验证正常帧 $k$ 不降且冻结帧 $\pi < 0.2$；然后**只单跑一阶段（40 ep）**，必须同时满足 `pi_trans_frozen ≤ 0.30`、`gain_ratio_frozen ≤ 0.50`、且一阶段 `full / rand25` 不劣于 `PCM4`（`10.36% / 13.47%`），达标后再进二阶段，不达标立刻放弃。
- **如果不救**：沿用 `PCM4` 一阶段（`fuse_frozen_weight=1.0`），在遮挡序列上由 `PCM5` 新策略将 `learned` 压至 `~14.9%`（已大幅优于 `PCM4` 旧策略 `21.72%` 和 Baseline `43.68%`），论文中将动作 D 实验 #6 作为诚实的负面消融记录。

### 1.2 D2：`U_pose0`（不确定性 `s0` 误差相关性）
- **当前状态**：`PCM4` 原版 `U_pose0`（仅读 `h0` 1024 维）在 `m2_tree` 上 Spearman = `0.237`（在 Path A 上已实现 `s0` 开启双赢 `s0=0`）；原版 `--s0_use_xi true` 拼接 256 维 `x_i` 导致 6 条训练集过拟合，Spearman 暴跌至 `0.098`。
- **如果决定要救（轻量低维方案，绝不再拼 256 维 `x_i`）**：
  - 仅在 `h0`（1024 维）后拼 **4 维低维物理量** `[lv_p (2维), tau_feat (1维), p_still (1维)]`，并在 `U_pose0` 隐藏层加入 `Dropout(0.2)` 防过拟合。
  - 建议与 D1 分开测试（控制单一变量），一阶段验收门槛 `spearman_s0_pose0_err ≥ 0.30`。
- **如果不救**：保持 `s0_use_xi=False`，直接使用现有 `PCM4` 原版 `U_pose0`。

---

## 2. 已完成：去动作 D 的 `PCM5` 干净二阶段定稿（seed 0）

- [x] 撤回 `PRESETS['PCM5']` 中的动作 D 默认值（`fuse_frozen_weight=1.0, s0_use_xi=False`）并同步服务器通过单测
- [x] 基于 `pcm4_ground_s1_gpu4_s0/checkpoints/stage1_last.pth` 跑标准 40 轮二阶段（加 `--freeze_est_epochs 10`，`pcm5_ground_s2_fe10_gpu2_s0`）+ 完整矩阵 + `policy_signal=zero` 消融 + `call_gaps.json`（`full 6.73% / learned 7.22%@26.2% / match25 6.99%@25.8%`，`match25` 相比 `s0=0` 净胜 `-0.56%`）
- [x] 对比 `PCM5 Phase 1`（`freeze_est_epochs=0`）、`Path A`（冻结主干 20 轮）与 `PCM4` 二阶段，记录至 [Result.md](Result.md) 第 11 节并推送 GitHub

---

## 3. 已完成：`PCM6` 两阶段完整训练与评测（GPU 2，11GB 显存限额，seed 0）

- [x] 实现 `--preset PCM6`（`pcm_version=6`）并同步本地与服务器通过单元测试：
  1. **D1 解耦版（`--fuse_decoupled true`）**：`L_gain`（仅在正常+无纹理帧上训练 `alpha, beta`）与 `L_gate`（在正常+运动冻结帧上按轮次均衡训练 `a, c`，`k` detach），封死压低全局 `k_trans` 的优化捷径；
  2. **二阶段 `freeze_est_epochs` 余弦学习率修复（`--est_lr_after_freeze true`）**：估计器在第 10 轮解冻时从峰值 `lr_est=1e-5` 重新开始 1 轮预热 + 余弦退火（冻结期 `lr_est=0`）；
  3. **确定性阈值 `match10` 评测支持（`--extra-match 10`）**：`test_crvio.py` 对 `<20%` 目标加密二分至 12 步，`benchmark.py` 支持 `--extra-match 10` 直接对比 `rand10`；
  4. **显存控制（`--batch_size 16 --grad_accum 2 --max_vram_gb 10.2`）**：等价有效 batch=32（486 步/轮），实测 `8,268 MiB < 11 GB`。
- [x] 完成 `pcm6_ground_s1_gpu2_s0` 与 `pcm6_ground_s2_gpu2_s0` 全套训练、主矩阵（含 `match10`）、`s0=0` 消融、间隔统计与机制诊断，归档至 [Result.md](Result.md) 第 12 节：
  - **达标项**：一阶段 `pi_trans_frozen=0.275 ≤ 0.30`、`gain_ratio_frozen=0.425 ≤ 0.50`、正常帧 `k_trans=0.701` 不坍缩；二阶段 `spearman_s0_pose0_err=0.333`，遮挡 `m3_occlusion01` `full/learned/match25` 全面压至 **`13.82% / 13.75% / 13.80%`**，`m2_street2 match25=3.50%`、`m2_tree VAL=9.06%`、4 序列总 `full=9.12%` 均创最佳；同主干下 `match25 (8.73%)` 胜 `rand25 (10.24%)` **`-1.50%`**、`match10 (12.55%)` 胜 `rand10 (12.65%)`，且 `learned/match25` 双双全面战胜 `s0=0`。
  - **待权衡项（`PCM5` vs `PCM6` 选型）**：`PCM6` 在 `m2_building2` 上因无视觉基线 `rand0` 偏高（`22.61%` vs `PCM5 9.33%`，与 `g_trans` 升高及微批 `bs=16` 下 `inertial_encoder` `BatchNorm1d` 统计差异有关）拉高了 3 序列主表均值（`8.73%` vs `PCM5 6.99%`）。下一步可二选一：
    1. **直接复用 `PCM4_S1` 主干 + `PCM6` 二阶段改进（`--est_lr_after_freeze true` + `match10`）**：跑 1 次 40 轮二阶段（约 3.5h），检验在不改动一阶段正常序列主干的前提下能否把 `PCM5 (fe=10)` 的 `match25 6.99%` 进一步压至 `~6.5%`；
    2. **在空闲大显存卡上用原生 `bs=32` 复验 `PCM6`**（排除 `bs=16` `BatchNorm1d` 影响），或直接锁定 `PCM5`/`PCM6` 进入多随机种子与测速定稿。

---

## 4. 已完成：`PCM6v2` 两阶段完整训练与 10% 专用策略（GCP L4，原生 `bs=32`，seed 0）

- [x] 实现 `--preset PCM6v2` 并同步本地与服务器通过单元测试（修复 `PCM6` 正常帧门控半开抖动与 `bs=16` 微批偏差）：
  1. **门控截距保底 + 正常帧锚定（`--gate_a_min 2.5 --gate_clean_only_weight 0.25`）**：训练步后投影约束 `a ≥ 2.5`（不破坏评测 `all_rejected`），迫使 `L_gate` 靠增大斜率 `c` 关冻结帧，保住正常帧 `pi_clean ≥ 0.85` 不抖动；
  2. **原生 `batch_size=32`（`--batch_size 32 --grad_accum 1`）**：在 GCP `pcm6v2-l4`（1× L4 24 GB）恢复原生 32 批大小（486 步/轮），排除 `bs=16` 下的微批 `BatchNorm1d` 与空桶偏差；
  3. **完整评测 + 10% 专用策略**：串行完成 `pcm6v2_ground_s1_l4_s0` → `pcm6v2_ground_s2_l4_s0`（25% 主矩阵含 `match10` + `s0=0` 消融 + `call_gaps` + `diag`）→ `pcm6v2_ground_s2_u10_l4_s0`（10% 专用二阶段），总耗时 `14.36h` 自动关机并已归档至 [Result.md](Result.md) 第 13 节：
     - **实测亮点**：正常帧门控稳定（`pi_trans_normal=0.876~0.882`、`a_trans=2.500`、`eps_mean` 骤降）；全视觉主表 `full 5.25%`、4 序列 `full 7.70%` 刷新全系列最佳；`m3_occlusion01` 稳健保持 `15.03%`；同主干下 `match25(s0=0)` 达 **`6.90% @ 25.29%`**（胜 `rand25 8.10%` `-1.20%`、胜 `interval4 7.00%`）、`match25(s0)` `7.06% @ 30.93%`、`match10(s0)` `8.54% @ 13.77%`。
     - **待决策分叉（进入第 5 节前二选一）**：
       1. 解决跨平台 `s0` 幅值漂移（当前 M3 用量倾斜至 `49%~53%`、M2 仅 `21%~23%`，导致 `match25(s0)` 反逊于 `match25(s0=0)`）后再定稿；
       2. 或直接基于现有主方案（`PCM6v2` 或 `PCM5`）锁定进入多随机种子复验与推理耗时测速（待用户确认后提交 Git 并推送）。

---

## 5. 已完成：`PCM6v3` 二阶段——因果在线 `s0` 归一化与去 `LayerNorm`（`pcm6v3_ground_s2_l4_s0`，seed 0）

- [x] 实现 `--preset PCM6v3`（`policy_s0_norm='causal_ema'`, `alpha=0.02`, `std_floor=0.20`, `clip=3.0` + 去掉 `RiskBucketPolicy` 跨异构特征 `LayerNorm(9)`）并通过本地与 `gpu-ly` 85 项单元测试；
- [x] 复用 `pcm6v2_ground_s1_l4_s0/checkpoints/stage1_last.pth` 在 GCP L4 跑完 40 轮二阶段、在 `gpu-ly` GPU 3 完成全套主矩阵 + `s0=0` 消融 + `call_gaps` + `diag`，归档至 [Result.md](Result.md) 第 14 节：
  - **跨平台对齐达成**：`match25(s0)` 各序列用量由 `PCM6v2` 的 `20.7%/22.9%/49.2%/53.5%` 收敛至 **`19.9%/25.5%/24.3%/25.4%`**；`match10(s0)` 达 **`9.00% @ 9.19%`**（双赢 `rand10 9.96%` 与 `s0=0 9.09%`）。
  - **重要发现**：去掉跨特征 `LayerNorm(9)` 后，不依赖高噪 `s0` 的纯“PCM 先验运动+静止风险桶”`match25(s0=0)` 刷出 **`6.63% @ 24.89%`**（4 序列 **`8.87%`**，`gap1=0.0%`，胜 `interval4 7.09%` `-0.46%`、胜 `rand25 8.44%` **`-1.81%`**），而 `match25(s0)` 为 `7.68% @ 23.22%`。
  - **待决策**：锁定基于干净 PCM 先验（`motion + p_still`）或 `PCM6v3` 主方案进入第 6 节多随机种子复验与推理耗时测速（`profile_cost.py`）。

---

## 6. 已完成：`PCM6v4` 快速消融与 `PCM7` 100-epoch（60+40）舍弃 `s0` 验证（seed 0）

- [x] **`PCM6v4` 单侧残差快速验证（`pcm6v4_fast_gpu1_s0`，GPU 1，20 ep 冻结主干）**：实测优化器将单侧 `ReLU(s0)` 分支压至严格 `0`（`s0` 开启与 `s0=0` 在 6 组模式及 `call_gaps` 上逐比特一致：`learned 6.65% @ 36.83%`、`match25 7.03% @ 24.30%`），证伪 `s0` 对纯物理先验桶的边际增益，结果已归档至 [Result.md](Result.md) 第 15 节；
- [x] **实现并跑完 `--preset PCM7`（`pcm_version=7`，100 ep = 60 S1 + 40 S2，`pcm7_ground_s1/s2_gpu4_s0`，GPU 4 L40S，原生 `bs=32`）**：完整矩阵、逐序列用量与诊断归档至 [Result.md](Result.md) 第 16 节：
  - **策略与门控正常**：3 维 `[rot_norm, trans_norm, p_still]` 跨平台用量对齐（`22.35%~28.48%`、`gap1=0.0%`），`match25 (10.86%)` / `learned (10.52%)` 均胜同主干 `rand25 (11.39%)` 与 `interval4 (11.04%)`，冻结门控 `pi_trans_frozen=0.227 / 0.265` 创系列最低；
  - **关键归因（60 轮一阶段过拟合）**：Ground 一阶段在 Ep 34~39 达到最佳（Ep 39 `VAL full 8.83% / VAL_rand25 8.07%` 优于 `PCM6v2` 40 ep 的 `9.58% / 8.27%`），40→59 轮严重过拟合（`VAL full` 恶化至 `11.35%`，`S2 m2_building2 rand0 35.48%`），导致 `full=7.28%`、`match25=10.86%`。
- [x] **跑完严格冻结协议 `40+40` 版 `--preset PCM7`（`pcm7_40_40_ground_s1/s2_gpu4_s0`，GPU 4 L40S，原生 `bs=32`）**：归档至 [Result.md](Result.md) 第 17 节，精确解开 `nll_s0` 真实作用：
  - 消除过拟合后全面反弹（`full 6.53%` / 4 序列 `8.24%`、`learned 9.39% @ 29.50%`、`match25 10.36% @ 22.81%`、`match10 12.49% @ 9.07%` 胜 `rand10 12.68%`），且 **`m3_occlusion01` 刷新全项目最低 `11.18%~11.36%`、`m3_varyingillu01` 达 `5.11%`**；
  - 但对比同 `40+40` 的 `PCM6v2`（`rand0 14.39%`, `b2=21.07%`）显著落后——代码核查确认 `pose0_nll` 对 `pose0` 与 `h0_top` 均已 `.detach()`，移除 `U_pose0` 并未拿走主干梯度，而是因单种子 RNG 流 / `grad_clip` / 硬件环境差异落入“**M3 极强（`vi r2_imu=+0.861`）而 M2 纯惯性坍塌（`s2 r2_imu=-0.635`, `b2/s2 rand0=33.55%/26.68%`）**”的单种子局部极小，叠加更高视觉增益与 `m2_building2` 仅 `18.92%` 用量，拉低了主表精度。
- [x] **复用 `PCM6v2` Stage 1 训练 `PCM7` Stage 2（seed 0）**：`full 5.42%`、`learned 7.05±0.25% @ 29.59%`、`match25 7.52% @ 24.46%`、`match10 9.71% @ 9.22%`，见 [Result.md](Result.md) 第 18 节。

---

## 7. 后续论文定稿实验（待主方案锁死后执行）

- [x] 地面多随机种子复验（`PCM7` 40+40，seed 0、1、2），完整评测与跨训练种子统计见 [Result.md](Result.md) 第 19 节。
- [x] 启动并验收 `PCM7v2` 地面 Stage 2 配对消融。复用 `PCM7` seed 1 的 Stage 1，关闭 `1/dist²`，保留 `win_drift`。本地与 `gpu-ly` 各通过 88 项测试。北京时间 `2026-12-03 04:08:23`，`gpu-ly` GPU 0 上的 `pcm7v2_s2_gpu0` 通过 `ep 0 iter 20/486` 的启动检查，验收记录为 `results/pcm7v2_s2_from_7s1_gpu0_s1/startup_acceptance.json`。
- [x] 归档 `PCM7v2` 消融训练和评测结果（`pcm7v2_s2_from_7s1_gpu0_s1`，见 [Result.md](Result.md) 第 20 节）：同 `seed 1` S1 下全面超越 `PCM7`（`learned 6.86% @ 29.08%`、`match25 6.77% @ 26.54%` 胜同主干 `interval4 7.82%`、`match10 8.32% @ 10.58%` 胜 `rand10 9.87%`），确认地面与 KITTI 统一采用 `PCM7v2`。
- [x] 补齐并归档地面 `PCM7v2` Stage 2 全部三个种子（`seed 0 / 1 / 2`，复用既有 `PCM7` S1）并完成跨种子均值±标准差汇总（见 [Result.md](Result.md) 第 20 节）：`learned 8.12±0.95% @ 27.89%`（省 `1.58%` 视觉）、`match25 8.14±1.11% @ 24.65%`（3/3 种子全胜同主干 `PCM7 8.67%` 与 `interval4 8.86%`、大幅击败 `rand25 9.19%`）、`match10 10.38±1.68% @ 9.94%`（击败 `rand10 11.67%`）。
- [x] 实测计算开销与真实推理延迟（[tools/profile_cost.py](Innovation/PCM3/tools/profile_cost.py)，见 [Result.md](Result.md) 第 22 节）：完成 `collect_diag=False` 零回归推理优化（真实 `PCM7v2` 权重校验 `max_diff = 0.0`、全套 `95/95` 单测通过）与 L40S/CPU 对比测速。`PCM7v2` 仅 `50.48 M` 参数（`Policy_net` 仅 `163` 个参数，较 `B0` 小 `2066×`），满帧算力仅多 `+0.026%`（`7,783.97` vs `7,781.94 MMAC`，视觉占 `99.74%`），L40S `@25%` 仅 **`3.23 ms`（`309.8 FPS`）**、CPU `@25%` 仅 **`26.77 ms`（`37.4 FPS`）**（vs `PCM6v2` CPU `74.80 ms / 13.4 FPS`）。
- [x] KITTI 数据准备（10 条序列，22,400 张左目图像、IMU 与位姿）。`gpu-ly:/home/ubuntu/dataset/lp/KITTI` 及软链 `data/data_kitti` 均通过清单校验，本地副本已清理。
- [x] KITTI 同划分跨数据集对照验证（`6 训 1 验 3 测`，`seed 0`，见 [Result.md](Result.md) 第 21 节）：完成 `PCM7v2 mixed`、`PCM7v2 clean (--perturb none)` 与同划分 `Baseline B0 (eval_last + eval_best + blank)` 全矩阵与退化评测——`PCM7v2` 在 `blank` 退化下以 `12.49%–13.27%`（用量稳守 `22.97%–28.55%`）大胜 `B0`（`25.64%–28.73%`，策略用量失控至 `55.48%`），纯惯性与旋转全优；`--perturb none` 过拟合且门控坍缩（`9.00%` / `blank 58.50%`）；`B0 eval_best` 已补充归档（`policy 2.90±0.05% @ 22.94%`，与 `eval_last 2.94%` 一致）。

---

## 8. 论文最终单变量消融计划（基于定稿 `PCM7v2`，统一 `seed 1` 对照）

- [ ] **P0（最优先，GPU 1 启动中）**：拔掉物理一致性门控开关（`--preset PCM7v2 --pcm_gate false`，地面 `40+40`，`seed 1`，对照 `PCM7v2 seed 1` 验证遮挡与冻结帧门控贡献）
- [ ] **P1**：拔掉陀螺仪直接积分通路（`--preset PCM7v2 --gyro_shortcut false`，地面 `40+40`，`seed 1`，拆解旋转收益与融合/策略收益）
- [ ] **P2**：二阶段拔掉多步累积终点漂移监督（复用 `PCM7 seed 1` 一阶段权重，仅跑二阶段 `--preset PCM7v2 --policy_rel_drift false`，40 ep）
- [ ] **纯推理轻量消融（免重训）**：① 停车软零速锁定开 vs 关（室内停车漂移对照）；② 地面同口径合成 `blank` 退化评测（修复版 `Baseline blank_policy` vs `PCM7v2 blank_match25`）
