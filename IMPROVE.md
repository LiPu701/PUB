# PCM4 → PCM5 改进实施文档（IMPROVE.md）

> **文档目的**：面向接手开发的 AI 工程师，基于当前已完成的 `PCM4` 一/二阶段实测结果与诊断证据，给出可直接落地的代码改造方案、数学公式、接口约束、分阶段实验路线与验收指标。
> **代码位置**：
> - 本地：`d:\Pub\Innovation\PCM3\`（`PCM3`、`PCM4` 与后续 `PCM5` 共用此代码库，通过 `--preset` 切换）
> - 服务器：`ssh gpu-ly`，路径 `/home/ubuntu/VIO/Innovation/PCM3/`
> - 数据集：`/home/ubuntu/dataset/lp/data_ground`（软链至 `./data/data_ground`），训练图像缓存 `./cache/ground_256x512`

---

## 1. 必须遵守的硬性约束（边界与公平性）

1. **输入与协议公平性（不可违反）**：
   - **原始输入 `imgs`、`imus` 分毫不改**：严禁按平台（M2DGR/M3DGR）或按序列统计量对模型输入做预先归一化（线上流式推理无序列先验，且对 Baseline 不公平）。
   - **主任务协议锁定**：保持 `seq_len = 11`（`T = 10`）、估计器主任务损失 `100 * angle_MSE + translation_MSE`、地面数据划分（6 训 / `m2_tree` 验 / 3 主表测 / `m3_occlusion01` 压力测）与固定段长 `[5, 10, 15, 20] m` 不变。
   - **归一化只允许出现在训练期 Loss 内部**：使用真值路程做相对归一化仅用于训练期策略目标函数，测试推理期完全不依赖真值或损失函数。
2. **向后兼容（不可破坏）**：
   - `--preset PCM3` 与 `--preset PCM4` 的权重结构、前向数值行为、旧 checkpoint 严格加载（`checkpoints/pcm3_g/stage1_last.pth`、`results/pcm4_ground_s1_gpu4_s0/checkpoints/stage1_last.pth`）以及全部既有 `pytest`（当前 80 passed）必须保持 100% 通过。
   - 所有新功能必须做成独立 CLI 开关（旧预设默认关闭），并汇总到新预设 `--preset PCM5`（`pcm_version = 5`，`build_model` 与 `tools/benchmark.py` 扩展支持 `(3, 4, 5)`）。
3. **服务器执行规范**：
   - 每次实验严格仅用 **1 张 GPU**，同时设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<物理卡号>`，代码内传 `--gpu 0`。
   - 开跑前确认 Grafana（`http://10.15.198.200:3000`）与 `ssh gpu-ly nvidia-smi` 空闲卡；所有训练必须在 `tmux` 中运行。

---

## 2. PCM4 实测现状与 4 个待解核心问题

### 2.1 现有实测成绩（地面 3 条主表正常序列均值 `t_rel (%) / r_rel (°/100m)`）

| 测试模式 | Baseline 修复版 (`wd=0, λ=2e-6`) | `PCM3` 一阶段 (`seed 0`) | `PCM4` 一阶段 (`s1_gpu4_s0`) | **`PCM4` 二阶段 (`s2_gpu0_s0`)** |
| :--- | :---: | :---: | :---: | :---: |
| `full` (100%) | 10.71 / 64.63 | 7.13 / 18.83 | 10.36 / **15.06** | **`6.38`** / 19.13 |
| `rand50` (50%) | 12.96 / 63.47 | 8.60 / 17.28 | 12.34 / **14.50** | **`6.30±0.16`** / `15.26±0.15` |
| `rand25` (25%) | 14.80 / 68.82 | 9.91 / 17.31 | 13.47 / **15.79** | **`6.76±0.35`** / `16.26±0.14` |
| `interval4` (25%) | — | — | — | **`6.57`** / `16.09` (u=25.0%) |
| `rand10` (10%) | 15.65 / 74.30 | 14.03 / 17.72 | 14.50 / **16.99** | **`7.95±0.34`** / `17.42±0.14` |
| `rand0` (~0.05%) | 18.85 / 77.34 | 29.07 / 19.63 | 14.50 / **18.18** | **`11.97`** / `18.95` |
| `learned` (策略) | 16.18 / 84.29 (36.0%) | 未训 | 未训 | **8.02±0.20** / 16.03 (u=35.9%) |
| `match25` (阈值) | — | — | — | **9.78** / 16.14 (u=31.9%) |
| `m3_occlusion01` (`full` / `rand25`) | 48.64 / 35.38 | **14.45** / 15.72 | 29.11 / 20.54 | 23.89 / **`13.78`** |

**核心结论**：`PCM4` 二阶段估计主干已经极强（全预算段大幅领先 `PCM3` 与 Baseline，彻底解决低调用率崩坏），但**学到的调用策略 `learned (8.02% @ 35.9%)` 与 `match25 (9.78% @ 31.9%)` 输给了同主干的 `interval4 (6.57% @ 25.0%)` 和 `rand25 (6.76% @ 25.2%)`**。

### 2.2 四个经代码与实测证实的核心问题

1. **问题 1：M2/M3 跨平台数据差异导致策略走“平台指纹捷径”**
   - **实测根因**：
     - 硬件指纹：M2DGR 加速度标准差 `0.57~1.68 m/s²`，M3DGR 为 `0.19~0.59 m/s²`，区间完全不重叠，被 1024 维 `h_top` 完整携带；
     - 奖励失衡：训练集 M3 旋转平方 `rot_rms²` 比 M2 大 4~20 倍，在全局单一门槛 `lambda_c` 下，策略认出 M3 就狂开（`m3_varyingillu01: 68.1%`，`m3_occlusion01: 80.1%`），认出 M2 就压死（`m2_street2: learned 7.6% / match25 1.4%`）。
2. **问题 2：不确定性 `s0` 未发挥主导作用**
   - 实测 `pcm4_ground_s2_gpu0_s0/checkpoints/stage2_last.pth` 中 `Policy_net.net.0.weight` 范数：
     - `h_top (1024维)`：`21.82`（占平方能量 **93.8%**）
     - `z_hat (56维)`：`5.15`（5.2%）
     - `s0 (6维)`：仅 **`1.73`（0.59%）**；`tau (1维)`：仅 **`0.75`（0.11%）**。
   - 同时 `U_pose0` 自身的 `m2_tree` Spearman 相关性目前为 `0.237`（偏相关 `0.234`），仍有提升空间。
3. **问题 3：冻结帧平移门控放弃仍不够彻底**
   - `PCM4` 已将冻结帧平移门 `pi_trans_frozen` 从 `PCM3` 的 `0.995` 降至 `0.694`（`m2_street2` 冻结误差从 `75.47%` 降至 `26.55%`），且 `nis_trans` 区分度已高达 `5.8~10.3`（正常仅 `~0.3`）；
   - 但因冻结帧画面干净导致基础增益 `k_trans` 抬升至 `~0.85`，乘以 `0.694` 后 `gain_ratio_frozen = 1.013`（仍偏高），目标需把 `pi_trans_frozen` 压至 **`≤ 0.30`**、`gain_ratio_frozen ≤ 0.50`。
4. **问题 4：视觉调用策略存在“单步短视 → 扎堆连点 + 超长失明”**
   - 实测 `*_raw.npz` 逐帧调用间隔：
     - `interval4`：背靠背连点（`gap=1`）**`0.0%`**，最长盲区 **`4 步`**（0.27s）；
     - `learned` / `match25`：**`80%~88%` 的调用是背靠背连点（`gap=1`）**，却在平缓路段出现 **`55 ~ 430 步`（3.7 ~ 28.7 秒）超长断档**！
   - 数学根因：① 二阶段 `select` 损失对单步独立 MSE 做 `.detach()`，产生逐帧非黑即白的 Bang-Bang 开关（弯道整片连点、直道整片全关），看不到轨迹积分误差按 $N^2$ 放大的规律；② `tau_feat` 在 `pcm_tau_max = 9` 步（0.6s）处被硬截断，超过 9 步后策略失去时间感知。
   - 注：已通过 `results/pcm4_paired_ground_20261126a`（53,712 次配对 rollout）验证，短视野 `h=5/15` 的延迟收益反转幅度 `≥5mm` 仅 `0.4%~3.9%`，单纯用短视野延迟标签重训不足以解决问题，必须从**累积风险决策结构 + 窗口累计漂移损失**入手。

---

## 3. 详细代码改造方案（4 项动作）

### 动作 A + B：去指纹低维输入 + 累积风险桶策略（`RiskBucketPolicy`）

**涉及文件**：`crvio/vio.py`、`crvio/config.py`

#### 1. 新增配置开关
- `--policy_type`：`choices=['mlp', 'risk_bucket']`，`PCM3/4` 默认 `'mlp'`，`PCM5` 默认 `'risk_bucket'`。
- `--policy_input_mode`：`choices=['s0_motion', 's0_only']`，默认 `'s0_motion'`（便于后续消融对比“仅用不确定性 `s0` + 静止”与“加先验运动幅值”）。
- `--risk_r_min`：`float`，默认 `0.025`（阈值 $\theta=1.0$ 时，对应最长保底盲走上限约 40 步 ≈ 2.7 秒，彻底杜绝 300~400 步长盲区且不依赖 9 步截断）。
- `--risk_alpha_init`：`float`，默认 `4.0`（控制 sigmoid 陡峭度；可学习参数 `log_alpha` 保证 $\alpha > 0$）。

#### 2. 策略网络结构 `RiskBucketPolicy(nn.Module)`
- **彻底砍掉 1024 维 `h_top` 与 56 维原始 `z_hat`**，物理切断硬件底盘震动指纹。
- **输入特征 $u_t$（全部 `detach`，在编码图像前因果可得）**：
  - `s0_motion` 模式（9 维）：
    $$u_t = \Big[\, s_t^0 \;(6\text{ 维}),\;\; \|r_{p,t}\|_2 \;(1\text{ 维}),\;\; \|t_{p,t}\|_2 \;(1\text{ 维}),\;\; p_{\text{still}, t} \;(1\text{ 维}) \,\Big]$$
    其中 $r_{p,t}, t_{p,t}$ 为 `PCM_net.readout(ib['z_hat'])` 的归一化读出（仅用全训练集全局常数 `b_R, b_d`，不含任何平台/序列信息），$p_{\text{still}, t} = \text{info0['p\_still']}$。
  - `s0_only` 模式（7 维）：$u_t = [s_t^0, \; p_{\text{still}, t}]$。
- **单步正风险增量 $\Delta r_t$**：
  - 轻量 MLP：`LayerNorm(in_dim) -> Linear(in_dim, 32) -> LeakyReLU(0.1) -> Linear(32, 1)`，记输出为 $m_t$：
    $$\Delta r_t = (1 - p_{\text{still}, t}) \cdot \text{Softplus}(m_t) + r_{\min}$$
  - **初始化要求（防止二阶段初期梯度消失）**：将末层 Linear 的 `weight` 设为小值（如 `std=0.01`），`bias` 初始化为 `_inv_softplus(0.25 - r_min)`，使初始 $\Delta r_t \approx 0.25$、约每 4 步攒满阈值 $\theta = 1.0$（初始平均调用率自然落在 ~25% 左右）。
- **累积风险桶递推与输出 logits**：
  - 维护标量状态 $R_{\text{prev}} \in \mathbb{R}^{B \times 1}$（序列起点初始化为 `0`）：
    ```python
    R_now = R_prev + delta_r                      # (B, 1) 决策前累计风险
    alpha = F.softplus(self.alpha_raw)            # 正斜率
    theta = F.softplus(self.theta_raw)            # 正阈值，初始化为 1.0
    call_logit = alpha * (R_now - theta)          # (B, 1)
    logits = torch.cat([call_logit, torch.zeros_like(call_logit)], dim=-1)  # (B, 2): idx 0=call, idx 1=skip
    ```
  - 决策后状态更新：
    - **训练期**：`R_next = (1.0 - a) * R_now`，其中 `a` 为 Gumbel-Softmax 直通变量 `a_ST`（**不要对 `a` 做 `.detach()`！** 这样前向 `a=1` 时 `R_next` 严格归零，反向保留穿过桶清零动作的梯度；但在第 0 步强制调用时 `a=1` 直接清零）。
    - **推理期**：`R_next = (1.0 - a) * R_now`（与训练前向严格一致）。
  - 注意：`logits` 保持 `[call, skip]` 顺序，使 `F.softmax(logits, -1)[:, :1] == torch.sigmoid(call_logit)`，直接无缝复用现有 `_decide`、`test_crvio.py`、`match25` 阈值标定与 `benchmark.py`！

#### 3. 状态兼容处理（重要工程细节）
- 现有代码多处直接写 `h, c, tau = state`（包括 `tests/test_pcm.py`）。
- 建议方案：**不要破坏 3 元组 `VIOState(h, c, tau)` 的默认解包**，可选择以下两种干净做法之一：
  1. 在 `VIOState` 中增加第 4 个默认字段 `risk: Optional[torch.Tensor] = None`，并仅在 `vio.py` 内部统一用属性 `state.h, state.c, state.tau, state.risk` 访问（同时核查全仓库 `h, c, tau =` 解包处，只有 `vio.py` 内 2 处，把它们改为属性访问，外部旧单测若构造 3 参 `VIOState(h, c, tau)` 自动获得 `risk=None` 100% 兼容！）；
  2. `init_state` 初始化 `risk = torch.zeros(B, 1, device=device)`，若 `state.risk is None` 视作 `torch.zeros_like(state.tau)`。
- **权重加载兼容**：从 `PCM4` 的 `stage1_last.pth` 用 `--pretrain` 启动 `PCM5` Stage 2 时，`train_crvio.py` 第 225 行已允许 `Policy_net.*` 缺失并重新初始化；需确保当 `pretrain` 里含旧 `CallPolicy` 权重而新模型是 `RiskBucketPolicy` 时，加载逻辑主动跳过 shape/name 不匹配的 `Policy_net.*` 键（打印日志说明 `Policy_net` 重新初始化），这样可直接复用已训好的 `pcm4_ground_s1_gpu4_s0/checkpoints/stage1_last.pth` 跑 Phase 1，省掉重训一阶段的 4 小时！

---

### 动作 C：二阶段策略目标——路程归一化单步 `select` + 窗口终点累计漂移损失

**涉及文件**：`crvio/losses.py`、`crvio/config.py`

#### 1. 新增配置开关
- `--policy_rel_drift`：`bool`，`PCM3/4` 默认 `False`，`PCM5` 默认 `True`。
- `--lambda_win_drift`：`float`，默认 `1.0`（窗口终点累计漂移项相对单步相对 `select` 的权重）。
- `--policy_dist_floor`：`float`，默认 `0.05`（单位米，防止静止窗口除零；约等于 10 步低速微移动）。

#### 2. 精确公式（**只改策略项，估计器 `l1 + lambda_0 * l0` 保持一字不动**）
设 `k = opt.t0_from_step`（默认 `1`，即决策步 `t = 1..T-1` 共 9 步），`a = out['a'][:, k:, 0]`（形状 `(B, T-k)`，含直通梯度）：

1. **窗口真实路程归一化分母（仅训练时用 `gt` 计算）**：
   $$D_b = \max\!\left(\sum_{t=k}^{T-1} \|d_{b,t}^*\|_2,\;\; d_{\text{floor}}\right), \qquad b = 1,\dots,B$$
   同时取一个全局常数缩放因子 $S_{\text{ref}} = (T - k) \cdot b_d$（仅为了把归一化后的量纲维持在和原 `pose_loss` 同一数量级，不区分 M2/M3，避免破坏 `lambda_c` 初值尺度）。

2. **路程归一化的单步 `select` 损失（解决 M2/M3 奖励失衡）**：
   - 将每个样本的 `l0, l1` 按该样本窗口路程平方 $(D_b / S_{\text{ref}})^2$ 归一化（或更稳健地用 `w_b = (S_ref / D_b).clamp(max=5.0)` 加权，防止静止窗口梯度过大）：
     $$\mathcal{L}_{\text{select, rel}} = \text{mean}_{b, t \ge k}\!\left[ w_b^2 \cdot \Big((1 - a_{b,t})\,\text{SG}(\ell_{0,b,t}) + a_{b,t}\,\text{SG}(\ell_{1,b,t})\Big) \right]$$
   - 效果：动作剧烈的 M3 窗口 $D_b$ 大、$w_b$ 小，平稳的 M2 窗口 $D_b$ 小、$w_b$ 大，M2 与 M3 在同一相对漂移口径下公平竞争预算。

3. **窗口终点累计漂移损失 `L_win_drift`（加上而非替代，解决短视连点与长盲区）**：
   - 沿直通动作 $a_{b,t}$ 组合每步被选中的预测位姿增量（**对候选位姿做 `.detach()`，确保梯度只更新策略 `a`，不干扰估计器**）：
     $$\hat{p}_{b,t}^{\text{sel}} = (1 - a_{b,t})\,\text{SG}(\text{pose0}_{b,t}) + a_{b,t}\,\text{SG}(\text{pose1}_{b,t})$$
   - 在窗口 `t = k..T-1` 上分别累加平移向量与旋转欧拉角（小角局部累加，计算轻量、数值极其稳定）：
     $$e_{b,\text{rot}}^{\text{win}} = \sum_{t=k}^{T-1} (\hat{p}_{b,t,:3}^{\text{sel}} - g_{b,t,:3}), \qquad e_{b,\text{trans}}^{\text{win}} = \sum_{t=k}^{T-1} (\hat{p}_{b,t,3:}^{\text{sel}} - g_{b,t,3:})$$
   - 按窗口路程平方归一化并换算回每步平均尺度（除以 $(T-k)$）：
     $$\mathcal{L}_{\text{win\_drift}} = \text{mean}_b\!\left[ \frac{w_b^2}{T - k} \Big( 100 \cdot \text{mean}\big((e_{b,\text{rot}}^{\text{win}})^2\big) + \text{mean}\big((e_{b,\text{trans}}^{\text{win}})^2\big) \Big) \right]$$
   - 最终二阶段策略项：
     $$\mathcal{L}_{\text{policy\_task}} = \mathcal{L}_{\text{select, rel}} + \lambda_{\text{win\_drift}} \cdot \mathcal{L}_{\text{win\_drift}}$$
   - **为什么有效**：若策略连点前 2 帧后瞎走 7 帧，后 7 帧同向漂移在 $e^{\text{win}}$ 中按 $7^2 = 49$ 放大；而把 2 次调用均匀间隔开，同向漂移被打断，$e^{\text{win}}$ 显著变小——**在 `seq_len=11` 内就能直接教出抗连点、均匀校准的策略**。

> **实现注意**：务必在 `stage2_loss` 里检查，当 `policy_rel_drift=True` 时，日志同时打印 `select`、`win_drift`、`cost`、`lambda_c`，并用 `tests/test_pcm.py` 单元测试验证 `L_win_drift` 对 `RiskBucketPolicy` 参数有非零有限梯度、且对估计器主干参数梯度为 0。

---

### 动作 D：一阶段增强（压低冻结帧门控 `pi_trans_frozen ≤ 0.3` + 强化 `U_pose0`）

**涉及文件**：`crvio/pcm_losses.py`、`crvio/vio.py`、`crvio/config.py`

1. **增强 `L_fuse` 对运动冻结帧的关门推力**：
   - 新增 `--fuse_frozen_weight`（`float`，`PCM3/4` 默认 `1.0`，`PCM5` 默认 `4.0`）：
     - 在 `_balanced_bucket_mean` 中支持桶权重 `(1.0, 1.0, opt.fuse_frozen_weight)`（对应 `m_other`, `textureless`, `shut` 三个桶，仅对当前 batch 非空桶做加权平均），把运动冻结帧的关门梯度再放大 4 倍；
     - 保持完全自监督（仍基于运动读出误差，不引入人为硬编码门控标签）。
2. **增强 `U_pose0` 输入（提升 `s0` 的误差相关性）**：
   - 新增 `--s0_use_xi`（`bool`，`PCM3/4` 默认 `False`，`PCM5` 默认 `True`）：
     - 当 `s0_use_xi=True` 时，`U_pose0` 输入维度为 `H + x_dim`（`1024 + 256 = 1280`），喂入 `torch.cat([h0[-1].detach(), ib['x'].detach()], dim=-1)`，让不确定性头同时看到 LSTM 演化后的状态 `h0` 与当前步 IMU 投影特征 `x_i`（包含当前步瞬时角速度/加速度剧烈程度）。
   - 注意：仅在重训一阶段（Phase 2）时开启 `--s0_use_xi true`；在 Phase 1 复用现成 `PCM4` 一阶段权重时，必须保持 `--s0_use_xi false` 以匹配原 `U_pose0` 权重形状！

---

## 4. 分阶段执行与验证路线（严格先快后慢）

### Phase 1：快速策略验证（只重跑二阶段，约 1.5 小时，**不重训一阶段**）
- **起点**：直接加载已训好的 `results/pcm4_ground_s1_gpu4_s0/checkpoints/stage1_last.pth`（用 `--pretrain`，跳过旧 `Policy_net` 权重并初始化新的 `RiskBucketPolicy`）。
- **配置**：`--preset PCM5 --s0_use_xi false --stage 2`（启用动作 A + B + C，保持 `U_pose0` 兼容 `PCM4` s1 权重；`epochs_stage2 = 40`，`target_usage = 0.25`，`seed = 0`）。
- **同预算对照评测**：
  1. 跑 `tools/benchmark.py --dataset ground --include-policy`（自动测 `full / rand0 / rand10 / rand25 / rand50 / blank / learned / match25 / interval4`）；
  2. 加跑 1 组消融：`--policy_signal zero`（验证 `s0` 在新策略里确实带来净增益，对应 B6 vs B7）；
  3. 用脚本检查 `*_raw.npz` 的连点率（`gap=1`）和最大盲区（`max_gap`）。
- **Phase 1 验收门槛**（全部达标再进入 Phase 2）：
  1. **跨平台调用均衡**：`m2_street2` 调用率恢复到 **`15% ~ 35%`**（不再被饿死在 `1.4% ~ 7.6%`），`m3_occlusion01` 调用率显著低于之前的 `80%`；
  2. **时间分布健康**：`learned / match25` 的背靠背连点率（`gap=1`）从 `83%` 降至 **`< 25%`**，`max_gap` 从 `341~430` 步压至 **`< 40` 步**；
  3. **主表精度突破**：在 ~25% 视觉预算下，`learned` 或 `match25` 主表 `t_rel` **击败 `rand25 (6.76%)` 并逼近或击败 `interval4 (6.57%)`**！

### Phase 2：完整 `PCM5` 一阶段 + 二阶段定稿与多种子复验
- **条件**：Phase 1 验收通过后，合入动作 D（`--fuse_frozen_weight 4.0 --s0_use_xi true`）从头跑完整 `PCM5` Stage 1（40 ep）→ Stage 2（40 ep）。
- **Phase 2 验收门槛**：
  1. `pcm_diag.py`：`pi_trans_frozen ≤ 0.30`，`gain_ratio_frozen ≤ 0.50`，`m2_tree` `spearman_s0_pose0_err ≥ 0.30`（目标朝 `0.40` 靠拢），无纹理 `sigma_v ≥ 3`、停车净漂移 `< 0.10 m`；
  2. `benchmark.py --include-policy`：全视觉 `t_rel ≤ 6.5%`，`m3_occlusion01 full` 显著低于 `23.89%`（向 `14%` 靠拢），25% 预算下 `learned / match25` 稳定优于 `rand25` 与 `interval4`；
  3. 跑 `seed 0, 1, 2` 复验及 `tools/profile_cost.py` 实测真实推理延迟与总计算成本，结果统一归档至 `d:\Pub\Result.md`。

---

## 5. 开发交付与单元测试要求

实现代码后、启动任何 GPU 训练之前，**必须在 CPU 上全部通过以下检查**：
1. **旧版回归零破坏**：
   - `CUDA_VISIBLE_DEVICES="" pytest -q` 既有 80 项测试全部通过；
   - `checkpoints/pcm3_g/stage1_last.pth` 与 `results/pcm4_ground_s1_gpu4_s0/checkpoints/stage1_last.pth` 均能正常加载且推理输出与改动前一致。
2. **新增 `PCM5` 专项单元测试（写入 `tests/test_pcm.py`）**：
   - `test_pcm5_risk_bucket_resets_on_call_and_grows_monotonically_on_skip`：验证调用后风险桶严格清零、连续跳过时风险单调增长且最终触发调用（无 9 步截断死锁）；
   - `test_pcm5_risk_bucket_is_causal_and_ignores_htop`：验证 `RiskBucketPolicy` 不读取 `h_top`，且修改当前图像不改变策略决策与 `s0`；
   - `test_pcm5_window_drift_loss_trains_policy_only_and_handles_zero_dist`：验证 `L_win_drift` 在静止全零真值窗口不出现 NaN/Inf，对 `RiskBucketPolicy` 有非零有限梯度，且对估计器主干参数零梯度；
   - `test_pcm5_pretrain_from_pcm4_stage1_reinitializes_policy_cleanly`：验证从 `PCM4` stage1 checkpoint 启动 `PCM5` stage2 时顺利加载全部估计器与 `U_pose0` 权重、仅重置 `Policy_net`；
   - `test_pcm5_fuse_frozen_weight_amplifies_gate_closing_grad`：验证 `--fuse_frozen_weight 4.0` 相比 `1.0` 显著放大运动冻结帧对 `gate_c` 的关门梯度。
