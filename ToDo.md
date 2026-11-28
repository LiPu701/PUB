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

## 3. 后续论文定稿实验（待主方案锁死后执行）

- [ ] 地面多随机种子复验（`seed 1, seed 2` 完整 `Stage 1 + Stage 2`）
- [ ] 实测计算开销与真实推理延迟（`tools/profile_cost.py`）
- [ ] KITTI 跨数据集对照验证（如论文需要）
