# RESULT.md

## 1. 统一评测口径（地面机器人 M2DGR-Plus + M3DGR）

- **数据划分**（与 `Innovation/PCM3/benchmarks/protocol_v1.json` 一致）：
  - **训练集（6 条）**：`m2_bridge2`、`m2_street1`、`m2_switch`、`m3_dynamic01`、`m3_shaturn01`、`m3_wheelfloat01`
  - **验证集（1 条）**：`m2_tree`
  - **主表测试集（3 条，等权平均）**：`m2_building2`、`m2_street2`、`m3_varyingillu01`
  - **压力测试集（1 条，单独汇报）**：`m3_occlusion01`
- **评估指标**：
  - `t_rel (%)`：分段平移漂移 / 段长 × 100（地面固定段长 `5, 10, 15, 20 m`，步长 10 帧，无 Sim(3) 对齐）
  - `r_rel (°/100m)`：分段旋转漂移 / 段长（单位：度/100 米，非百分比）
  - `t_rmse (m)` / `r_rmse (°)`：逐帧区间相对平移 / 欧拉角 RMSE
  - `usage (%)`：实际调用视觉编码器的帧比例（含首帧强制调用）
- **多随机种子汇总**：单次运行内先算 3 条主表序列等权均值，再跨决策种子计算 `均值 ± 总体标准差 (ddof=0)`。

---

## 2. 现有地面实验结果总览（3 条主表正常序列均值）

单元格格式：**`t_rel (%) / r_rel (°/100m)`**。

| 测试模式 | Baseline 原版 (`last.pth`, $\lambda=3\times 10^{-5}$) | Baseline 原版 (`best.pth`, $\lambda=3\times 10^{-5}$) | PCM3 一阶段 (seed 0, 参照) | PCM3 nox (seed 0, 参照) | 旧直接融合 `bmr_g` (参照) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `full` (100%) | 27.34 / 22.56 | 28.23 / 24.42 | **7.13** / 18.83 | 8.22 / **17.50** | 9.44 / 17.82 |
| `rand50` (50%) | 27.34 / 22.56 | 28.23 / 24.42 | **8.60** / 17.28 | 10.22 / **15.98** | 9.23 / 17.28 |
| `rand25` (25%) | 27.34 / 22.56 | 28.23 / 24.42 | 9.91 / 17.31 | 11.73 / **15.87** | **9.07** / 17.57 |
| `rand10` (10%) | 27.34 / 22.56 | 28.23 / 24.42 | 14.03 / 17.72 | 13.63 / **16.45** | **10.24** / 18.56 |
| `rand0` (~0.05%) | 27.34 / 22.56 | 28.23 / 24.42 | 29.07 / 19.63 | 19.28 / **18.16** | **15.15** / 20.94 |
| `policy` (learned) | 27.34 / 22.56 (usage 0.94%) | 28.23 / 24.42 (usage 0.72%) | 未训二阶段 | 未训二阶段 | — |
| `m3_occlusion01` (`full`) | 29.14 / 26.00 | 29.51 / 24.45 | **14.45** / 22.24 | 14.62 / **19.81** | — |

> 注：PCM3 / PCM3 nox / `bmr_g` 数据摘自 `Innovation/PCM3/docs/PROGRESS.md`（学长已有地面一阶段记录），作为同口径参照。

---

## 3. 实验记录 #1：原版 Baseline（`baseline_ground_l3e5`）

### 3.1 实验配置
- **代码位置**：`/home/ubuntu/VIO/BaseLine/BaseLine_Code`（未改动 `model.py` 与训练数学逻辑）
- **配方**：严格沿用 *Visual-Selective-VIO*（ECCV 2022）原论文三段式配置
  - Warmup 40 ep（`lr=5e-4`，50% 随机视觉，冻结策略）→ Joint 40 ep（`lr=5e-5`，Gumbel-Softmax `temp=5·exp(-0.05·(ep-40))`）→ Finetune 20 ep（`lr=1e-6`），共 100 epoch
  - `Adam(betas=(0.9, 0.999), weight_decay=5e-6)`，`batch_size=16`，`seq_len=11`，`Lambda=3e-5`，`seed=0`
  - 初始化：加载 `pretrain_models/flownets_bn_EPE2.459.pth.tar`（匹配 45 个张量）
- **服务器产物路径**：
  - 权重与日志：`/home/ubuntu/VIO/BaseLine/BaseLine_Code/results/baseline_ground_l3e5/`（含 `warmup_last.pth`、`joint_last.pth`、`fine_last.pth`、`last.pth`、`best.pth`、`resume_state.pth`、`options.json`、`stdout.log`）
  - 评测结果：`results/baseline_ground_l3e5_eval_last/metrics.json`、`results/baseline_ground_l3e5_eval_best/metrics.json`

### 3.2 矩阵评测详情（`last.pth`，Epoch 99）
| Case | 决策种子 | Primary `t_rel` (%) | Primary `r_rel` (°/100m) | Primary `t_rmse` (m) | Primary `r_rmse` (°) | Usage (%) | 4 序列总 `t_rel` (%) | `m3_occlusion01` `t_rel` / `r_rel` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full` | 0 | 27.3437 | 22.5557 | 0.01857 | 0.1328 | 100.00 | 27.7924 | 29.1384 / 26.0048 |
| `rand50` | 0,1,2 | 27.3437±0.00 | 22.5557±0.00 | 0.01857 | 0.1328 | 50.16±0.64 | 27.7924 | 29.1384 / 26.0048 |
| `rand25` | 0,1,2 | 27.3437±0.00 | 22.5557±0.00 | 0.01857 | 0.1328 | 25.45±0.87 | 27.7924 | 29.1384 / 26.0048 |
| `rand10` | 0,1,2 | 27.3437±0.00 | 22.5557±0.00 | 0.01857 | 0.1328 | 10.71±0.45 | 27.7924 | 29.1384 / 26.0048 |
| `rand0` | 0 | 27.3437 | 22.5557 | 0.01857 | 0.1328 | 0.05 | 27.7924 | 29.1384 / 26.0048 |
| `policy` | 0–4 | 27.3437±0.00 | 22.5557±0.00 | 0.01857 | 0.1328 | **0.94±0.07** | 27.7924 | 29.1384 / 26.0048 |

### 3.3 逐序列明细（`last.pth` vs `best.pth`）
- **验证集 `m2_tree`**（Finetune 阶段）：Epoch 99 `t_rel=16.1259%`, `r_rel=30.0658°/100m`, `usage=0.625%`；最优验证 `best.pth` 对应 `m2_tree` `t_rel=15.2267%`。

| 测试序列 | `last.pth` `t_rel` (%) | `last.pth` `r_rel` (°/100m) | `last.pth` `t_rmse` (m) | `last.pth` `r_rmse` (°) | `last.pth` Policy Usage (%) | `best.pth` `t_rel` (%) | `best.pth` `r_rel` (°/100m) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m2_building2` (主表) | 46.7763 | 28.4656 | 0.02358 | 0.1096 | 1.02 | 47.7542 | 29.4975 |
| `m2_street2` (主表) | 16.8135 | 13.4930 | 0.00835 | 0.0884 | 0.91 | 18.4080 | 19.5674 |
| `m3_varyingillu01` (主表) | 18.4414 | 25.7086 | 0.02378 | 0.2004 | 0.88 | 18.5255 | 24.1837 |
| `m3_occlusion01` (压力) | 29.1384 | 26.0048 | 0.02676 | 0.1695 | 0.92 | 29.5080 | 24.4497 |

---

## 4. 关键诊断：原版 Baseline 视觉模态完全坍缩的实测根因

### 4.1 权重实测证据
检查 `checkpoints/warmup_last.pth`（第 39 轮，**尚未进入 Joint 阶段、未启用 `Lambda` 惩罚**）：
- **视觉编码器全部归零**：预训练加载时 FlowNet `conv1` 权重 RMS=`0.1269`、`conv6` RMS=`0.0120`；但到第 39 轮结束时，`conv1.0` ~ `conv6.1` 所有卷积层与 BN 层权重 RMS 全部变为 **`0.00000000`**，`visual_head.weight` 归零（`max=2.2e-7`），`Pose_net.rnn` 接收视觉特征的前 512 列权重 `rms=0.00000`（`max=0.00027`）。
- **IMU 分支正常存活**：`inertial_encoder.encoder_conv.0.weight` RMS=`0.0670`，`Pose_net.rnn` 接收 IMU 的后 256 列权重 `rms=0.00625`。
- 因此测试时无论是否输入图像，视觉分支输出恒为 0，导致 `full / rand50 / rand25 / rand10 / rand0 / policy` 所有模式的轨迹误差逐位完全相等。

### 4.2 三层叠加根因
1. **物理尺度失配（平移损失被旋转与 IMU 捷径淹没）**：
   - 实测 `data_ground` 6 条训练序列帧间真值：`rot_rms = 0.00716 rad`，`trans_rms = 0.01859 m`（15 Hz 慢速地面机器人，帧间位移远小于 KITTI 10 Hz 高速汽车）。
   - 代入原版 `pose_loss = 100 * angle_MSE + translation_MSE`，全零预测基线中旋转项 `0.005122`（占 **93.7%**），平移项仅 `0.000346`（占 **6.3%**）。
   - IMU 陀螺仪可直接拟合旋转，仅 4 个 epoch 就将 `pose_loss` 从 `0.4135` 压至 `0.00106`，第 9 轮降至 `0.000519`；视觉分支在 Warmup 含 9 层 `Dropout(0.2/0.5)` 且每步 50% 概率置零，早期梯度微弱。
2. **耦合 `Adam` 权重衰减放大器（把微弱视觉权重直接剃成 0）**：
   - 原版使用耦合 L2 衰减的 `torch.optim.Adam(lr=5e-4, weight_decay=5e-6)`，其更新为 $g_t = g_{\text{loss}} + \lambda_{\text{wd}} w$、$\Delta w = -\text{lr} \cdot \hat{m}_t / (\sqrt{\hat{v}_t}+\epsilon)$。
   - 当 $|g_{\text{loss}}| \ll \lambda_{\text{wd}}|w|$ 且 $\lambda_{\text{wd}}|w| \gg \epsilon=10^{-8}$ 时，分子分母的 $\lambda_{\text{wd}}|w|$ 约掉，衰减步长被放大为满额 `-lr = -5e-4`，数十个 batch 即可将 `conv6` / `visual_head` 推至 0，随后反向梯度严格为 0，链式反应将整个 FlowNet 剃成精确的 `0.00000000`。
3. **Joint 阶段惩罚系数 `Lambda` 尺度失配**：
   - 即使视觉健康存活，在未缩放的地面平移 MSE 下，每多开 1 步视觉带来的 `pose_loss` 边际收益仅约 `~6e-6`，而 KITTI 的 `Lambda=3e-5` 约为其 5 倍；在视觉已死的情况下，Epoch 40→49 仅 10 轮策略调用数即从 `2.75` 跌至 `0.00026`（`Policy_net` 最终输出偏置 `[-0.69, +0.69]`，测试 `usage=0.94%`）。

### 4.3 后续实验提示
- 当前 `baseline_ground_l3e5` 已作为**“原论文配方直接迁移地面机器人失效”**的完整基准证据归档。
- 若需训练一个**视觉不坍缩的 Baseline 强基线**用于论文公平对比，需同时解决上述三点：
  1. 将耦合 `Adam` 改为解耦 `AdamW`（或 `weight_decay=0`）；
  2. 合理平衡平移/旋转损失尺度（或按数据集方差归一化）；
  3. 按新的 `pose_loss` 量级重新标定 `Lambda`（或改为目标使用率自适应调节 $\lambda$）。
