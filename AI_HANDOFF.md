# AI 交接文档（AI_HANDOFF.md）

> **更新时间**：2026-11-29 19:20（Asia/Shanghai）
> **用途**：供新对话的 AI 快速接手本项目全部上下文、正在云端运行的 `PCM6v2` 训练任务、历史实验结论、代码/Git 状态与下一步验收及论文定稿流程。详细实验数据见 [Result.md](Result.md)，待办路线见 [ToDo.md](ToDo.md)。

---

## 1. 必须遵守的硬性规范

1. **沟通风格**（见 `README.md`）：`Do not send optional commentary!`，回复简洁、直接、基于实测数据，不发多余客套；用中文沟通，必要时用通俗类比解释机制。
2. **实验室服务器规范**（`gpu-ly`）：
   - **每次实验严格仅限使用 1 张 GPU**：务必同时设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<物理卡号>`，脚本内传 `--gpu 0`。
   - **所有训练必须在 `tmux` 中运行**，严禁触碰 `/home/ubuntu/dataset/` 下他人目录（仅操作 `/home/ubuntu/dataset/lp/`）。
   - **多用户共享显存**：启动前必查 `nvidia-smi`，如需限额使用 `--max_vram_gb` 并在启动后 25 秒实测 `nvidia-smi` 确认无物理 OOM。
3. **Google Cloud 费用安全规范**：
   - 用户 GCP 账号有 **\$310 赠金**（已升级且 `GPUS_ALL_REGIONS = 1.0`、`us-central1 NVIDIA_L4_GPUS = 1.0`）。
   - 当前 `pcm6v2-l4` 的脚本已配置**跑完自动 `sudo poweroff`** 停 GPU/CPU 计费；**拿回结果前切勿删除虚拟机（Delete），拿完所有权重与 JSON 确认无误后务必提醒用户 Delete 实例以停止约 \$0.5/天的持久化磁盘费**。
4. **代码与评测公平性红线**：
   - 保持 `--preset PCM3 / PCM4 / PCM5 / PCM6` 旧 checkpoint 与单测 **100% 向下兼容**；不要改动 `PCM_net.gate_params()` 的推理逻辑（`tools/pcm_diag.py` 与单测靠 `gate_a.fill_(-1e4)` 测 `all_rejected`）。
   - 保持 `Innovation/PCM3/benchmarks/protocol_v1.json` 冻结不变（额外阈值如 `match10` 通过 `--extra-match 10` 传入）。
   - 本地 `git status` 中 `D IMPROVE.md` 为用户主动删除，**提交时切勿暂存或恢复 `IMPROVE.md`**。

---

## 2. 正在运行的核心任务（接手后首要跟进）

### 2.1 GCP 虚拟机 `pcm6v2-l4` 实时运行详情
- **GCP 项目与实例**：
  - Project ID：`project-6fa160f7-235a-4039-908`（控制台左上角名称 `My First Project`；注意不要停在组织层 `saltymoon036-org`）
  - 实例名 / 区域：`pcm6v2-l4` / `us-central1-a`
  - 机型与镜像：`g2-standard-8`（**1× NVIDIA L4 24 GB**、8 vCPU、32 GB RAM、150 GB 持久化盘），镜像 `pytorch-2-9-cu129-ubuntu-2404-nvidia-580`（`/usr/bin/python3`，PyTorch `2.9.1+cu129`，`bf16=True`）
  - 网络合规：因组织策略 `constraints/compute.vmExternalIpAccess` 禁止 VM 分配公网 IP，采用 **`--no-address` + IAP 隧道 SSH + Cloud NAT（`nat-router-usc1` / `nat-cfg-usc1`）**。
- **正在跑的流水线（`tmux` 会话 `pcm6v2_full_l4`）**：
  - 启动时间：**2026-11-29 17:04+08:00**；17:11 实测稳定满速运行（L4 利用率 **`100%`**，显存 **`13.7 / 23.0 GiB`**，原生 `batch_size=32`，每轮约 **7.5 分钟**）。
  - 自动串行三段完整实验 + 自动关机停费（`SECONDS > 300` 退出时 `sync && sudo poweroff`）：
    1. **`pcm6v2_ground_s1_l4_s0`**（Stage 1, 40 ep + benchmark + `pcm_diag`）— 预计 **11-29 ~22:30** 完成
    2. **`pcm6v2_ground_s2_l4_s0`**（Stage 2 @ `target_usage=0.25`, 40 ep, `fe=10`, `est_lr_after_freeze=True` + 含 `match10` 主矩阵 + `s0=0` 消融 + `call_gaps` + `pcm_diag`）— 预计 **11-30 ~04:30** 完成
    3. **`pcm6v2_ground_s2_u10_l4_s0`**（Stage 2 @ `target_usage=0.10`, 40 ep 复用 S1 权重 + 含 `match10` 主矩阵 + `s0=0` 消融 + `call_gaps`）— 预计 **11-30 ~10:00** 完成
  - 预计总耗时约 **17～18 小时**，总费用约 **\$16**（赠金抵扣，GCP Billing 报表正常延迟数小时显示）。
- **结果持久化保存位置（虚拟机关机后 100% 保留在 150 GB 盘上）**：
  - 总状态与日志：`~/work/PCM3/results/pcm6v2_ground_full_l4_s0/{status.txt, pipeline.log, launch.sh}`
  - Stage 1：`~/work/PCM3/results/pcm6v2_ground_s1_l4_s0/{checkpoints/stage1_last.pth, diag_last.json, train.log}` 及 `_benchmark/{summary.json, manifest.json}`
  - Stage 2 (25%)：`~/work/PCM3/results/pcm6v2_ground_s2_l4_s0/{checkpoints/stage2_last.pth, call_gaps.json, diag_last.json, train.log}` 及 `_benchmark/`、`_zero_benchmark/`
  - Stage 2 (10%)：`~/work/PCM3/results/pcm6v2_ground_s2_u10_l4_s0/{checkpoints/stage2_last.pth, call_gaps.json, train.log}` 及 `_benchmark/`、`_zero_benchmark/`

### 2.2 常用 GCP 巡检与取回命令（用户在浏览器 Cloud Shell 执行）
- **查看实时进度（不影响后台 `tmux`）**：
  ```bash
  gcloud compute ssh pcm6v2-l4 --zone=us-central1-a --tunnel-through-iap --command="
  echo '=== STATUS ===' && cat ~/work/PCM3/results/pcm6v2_ground_full_l4_s0/status.txt
  echo '=== GPU ===' && nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv
  echo '=== LOG TAIL ===' && tail -n 5 ~/work/PCM3/results/pcm6v2_ground_s1_l4_s0/train.log ~/work/PCM3/results/pcm6v2_ground_s2_l4_s0/train.log ~/work/PCM3/results/pcm6v2_ground_s2_u10_l4_s0/train.log 2>/dev/null
  "
  ```
- **跑完自动关机后的取回流程**：
  1. 在 GCP 控制台 `Compute Engine → VM instances` 看到 `pcm6v2-l4` 变为 **`Stopped`** 后，点 **`Start`** 开机（或 Cloud Shell 执行 `gcloud compute instances start pcm6v2-l4 --zone=us-central1-a`）。
  2. 在虚拟机内把全部轻量 JSON 与日志打包成不到 1 MB 的 `pcm6v2_evidence.tar.gz`，用 `gcloud compute scp --tunnel-through-iap` 拉到 Cloud Shell 再从 Cloud Shell 右上角「Download」下载到本地归档；重要权重（3 个 `*_last.pth`）按需传回 Google Drive 或本地保存。
  3. 确认文件全部到手后，执行 `gcloud compute instances delete pcm6v2-l4 --zone=us-central1-a` 彻底停掉磁盘计费。

---

## 3. 其余环境与文件资产现状

### 3.1 本地工作区（`d:\Pub`，Windows PowerShell 5.1）
- **Git 状态（branch `main`）**：
  - 最新本地提交：`a0be8ee`（`Add PCM6 preset (D1 decoupled fuse, post-freeze cosine LR, match10) and archive GPU2 results`）。
  - **尚未推送到 GitHub**（`origin git@github.com:LiPu701/PUB.git`）：当前本机连 `github.com:22` 报 `Connection refused`，待网络恢复后执行 `git push origin main`。
  - **当前未提交改动（`PCM6v2` 新增代码，已同步到服务器和 GCP 虚拟机）**：
    - `M Innovation/PCM3/crvio/config.py`（新增 `PRESETS['PCM6v2']`、`--gate_a_min`、`--gate_clean_only_weight`、`CKPT_DEFAULTS`）
    - `M Innovation/PCM3/crvio/pcm_losses.py`（`_decoupled_gate_mean` 传入 `opt.gate_clean_only_weight`）
    - `M Innovation/PCM3/train_crvio.py`（`optimizer.step()` 后、EMA 更新前投影约束 `gate_a.clamp_(min=gate_a_min / PARAM_SCALE)`）
    - `M Innovation/PCM3/tests/test_pcm.py`（新增 `test_pcm6v2_gate_floor_keeps_clean_gate_high_and_closes_frozen_gate`）
    - `M ToDo.md`（新增第 4 节记录 `PCM6v2`）
    - `?? Innovation/PCM3/PCM6v2_Colab.ipynb`（完整的 Colab A100/L4 备用 Notebook，已通过 AST 语法校验）
    - `D IMPROVE.md`（用户手动删除，**保持未暂存，切勿提交**）
- **PowerShell 5.1 注意事项**：不支持 `&&`（请用换行 + `if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }`）；`python -c` 内慎用转义双引号。

### 3.2 实验室服务器（`gpu-ly` → `ubuntu@10.15.198.200:8419`）
- **配置**：5× NVIDIA L40S（46 GB/卡），`/opt/anaconda3/bin/python`（PyTorch 2.6.0+cu124），数据 `/home/ubuntu/dataset/lp/data_ground`（软链至 `PCM3/data/data_ground`），图像缓存 `PCM3/cache/ground_256x512`。
- **同步状态**：截至 2026-11-29 12:14，服务器端 `/home/ubuntu/VIO/Innovation/PCM3/` 已与本地 `PCM6v2` 代码完全同步且通过单测（`6 passed` + `4 passed`）；所有历史实验权重（Baseline、PCM3/4/5/6）均完整保留在服务器 `results/` 中。
- **连通性提示**：自 11-29 13:36 起本机 AI 终端连 `10.15.198.200:8419` 报 `kex_exchange_identification: Connection closed by remote host`，但用户本机客户端可连上。

### 3.3 Google Drive & Colab 资产
- **Google Drive**：`My Drive > LiPu > VIO_Colab/` 存有 `data_ground.tar`（4.63 GB）、`flownets_bn_EPE2.459.pth.tar`（147.6 MB）、`PCM3_code.zip`（728 MB，含 `PCM6v2`）。
- **Colab 额度**：用户还有 **200 CU**（目前网页端暂无可用 GPU 才切到 GCP L4；后续若 Colab G4/A100 恢复，可直接用 [PCM6v2_Colab.ipynb](Innovation/PCM3/PCM6v2_Colab.ipynb)）。
- **已装插件注意**：Antigravity 已安装官方 `gdrive` 插件（授权账号 `saltymoon036@gmail.com`），但在 Windows 中文用户名 `C:\Users\李菩\` 路径下，`gdrive.cmd` 与 `agy plugin-cli gdrive` 因 UTF-8/GBK 编码问题均报 `The system cannot find the path specified.`，无法通过 CLI 直接读写 Drive。

---

## 4. 科研进展与实验结论速览（地面机器人 M2DGR-Plus + M3DGR）

统一口径：6 训 / `m2_tree` 验 / 主表 3 正常序列（`m2_building2`、`m2_street2`、`m3_varyingillu01`）等权平均 / `m3_occlusion01` 单独作遮挡压力测试；固定段长 `5, 10, 15, 20 m`，无 Sim(3) 对齐，40+40=80 轮。单元格为 **`Primary t_rel (%) / r_rel (°/100m)`**。

| 实验版本（seed 0，详参 `Result.md`） | `full` (100%) | `rand25` (25%) | `interval4` (25%) | `learned` (`s0`) | `match25` (`s0`) | `m3_occlusion01` (`full` / `match25`) | 核心诊断与结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline 原版 (`wd=5e-6, λ=3e-5`) | 27.34 / 22.56 | 27.34 / 22.56 | — | 27.34 (u=0.94%) | — | 29.14 / — | 耦合 Adam 剃零 FlowNet，视觉完全坍缩 |
| **Baseline 修复版 (`wd=0, λ=2e-6`)** | **10.71** / 64.63 | 14.80 / 68.82 | — | 16.18 / 84.29 (u=36.0%) | — | 48.64 / 43.68(pol) | 视觉救活，但原策略学出平台捷径、逊于随机，遮挡越看越飘 |
| `PCM4` 二阶段（旧 MLP 策略） | **6.38** / 19.13 | **6.76** / 16.26 | **6.57** / 16.09 | 8.02 / 16.03 (u=35.9%) | 9.78 / 16.14 (31.9%) | 23.89 / 21.55 | 主干强，但旧策略严重连点（`gap1=80%+`）、跨平台失衡、冻结门控 `0.694` |
| `PCM5` Path A（冻 `PCM4_S2` 20ep） | 6.38 / 19.13 | 6.76 / 16.26 | 6.57 / 16.09 | **6.48 / 15.36** (u=32.1%) | **6.63 / 15.94** (25.8%) | 23.89 / 14.93 | 剥离主干漂移，证 `RiskBucketPolicy + L_win_drift` 有效且 `s0` 双赢 `s0=0` |
| `PCM5` Phase 2（原动作 D 消融） | 9.35 / 18.54 | 11.51 / 17.36 | 11.11 / 17.08 | 11.16 / 16.92 (26.8%) | 11.08 / 16.56 (29.5%) | 26.86 / 21.50 | **证伪原动作 D**：`fuse_w=4` 压低全局 `beta_trans`，`s0_use_xi` 过拟合（Spearman 跌至 `0.098`） |
| **`PCM5` 正式二阶段（去D + `fe=10`）** | 6.73 / 18.06 | 7.47 / 15.16 | 7.28 / 14.98 | 7.22 / **14.67** (u=26.2%) | **`6.99` / 14.81** (25.8%) | 30.36 / 16.34 | 标准 80 轮主表首次破 `7%`，`match25` 胜 `rand25` `-0.48%`、胜 `s0=0` `-0.56%`；但 `fe=10` 浪费前 10 轮余弦 LR（`||Δrnn||` 少 41%），遮挡 `full` 仍高 |
| **`PCM6`（D1 解耦 + LR对齐 + `match10`）** | 7.55 / **16.69** (4序 **9.12**) | 10.24 / 16.02 | 9.55 / 15.96 | 9.46 / 15.74 (26.4%) | 8.73 / 15.63 (25.2%)<br>`match10`: **12.55** vs `rand10` 12.65 | **`13.82` / `13.80`** | **D1 解耦彻底攻克遮挡**（`pi_trans_frozen=0.275`、`s0` Spearman=`0.333`、同主干 `match25` 大胜 `rand25` `-1.50%`、`m2_street2` 降至 `3.50%`、`m2_tree` 降至 `9.06%`）；但暴露两大副作用拉高 `m2_building2`（见下文） |

### 4.1 为什么设计 `PCM6v2`（精准修复 `PCM6` 的 3 个实测根因）
1. **修正常帧门控半开抖动（`--gate_a_min 2.5 --gate_clean_only_weight 0.25`）**：`PCM6` 中纯正常 batch 锚定权重仅 `0.05`，优化器把 `a_trans` 从 `4.20` 压到了 `0.701`，导致正常帧 `pi_trans ≈ 0.55` 卡在 sigmoid 最陡区剧烈抖动、`eps_mean` 飙至 `0.712`。`PCM6v2` 在训练步后投影约束 `a ≥ 2.5` 并提高纯正常锚定至 `0.25`，迫使门控靠抬高斜率 `c_trans` 关冻结帧（合成单测 `pi_clean: 0.61 → 0.834`，`pi_frozen = 0.268`）。
2. **恢复原生 `batch_size = 32`（`--grad_accum 1`）**：`PCM6` 受 GPU 2 11 GB 限制拆成 `bs=16 + grad_accum=2`，使无静止帧微批从 ~19% 暴涨到 ~45%（`still` 损失反弹 `+51%`）、`inertial_encoder` BatchNorm 与 EMA 噪声加倍，正好击中停车占 44% 且 IMU 可观性最低的 `m2_building2`（`rand0: 9.33% → 22.61%`）。在 GCP L4 (24 GB) 上直接跑原生 `bs=32` 根治该问题。
3. **补跑专用 10% 预算策略（`--target_usage 0.10`）**：`PCM6` 直接把 25% 策略硬拉高阈值到 `0.99219` 外推 `match10`，导致盲区撞上 `pcm_tau_max=9` 截断并退化为近乎固定 8~10 步间隔。`PCM6v2` 复用一阶段权重单独训练 10% 专用二阶段，正面对比 `rand10`。

---

## 5. 下一步接手清单（`PCM6v2` 完成后按顺序执行）

1. **拉取并全面验收 `PCM6v2`（GCP `pcm6v2-l4`）**：
   - 确认 `status.txt` 为 `exit=0 phase=complete`；拉回 `s1 / s2(25%) / s2(10%)` 的全部 `summary.json`、`zero_summary.json`、`manifest.json`、`diag_last.json`、`call_gaps.json`、`launch.sh`、`status.txt`。
   - **核心验收项**：
     - 门控双达标：一阶段 `pi_trans_normal ≥ 0.85`（告别半开抖动）且 `pi_trans_frozen ≤ 0.30`（保持强抗遮挡）；
     - 正常序列恢复：`m2_building2` 的 `rand0` 与 `match25` 是否回落到 `PCM5` 水平（`~6–9%`），从而实现 **Primary 3 序列 `match25 < 7.0%` 与 `m3_occlusion01 ~14%` 兼得**；
     - 策略与 `s0` 消融：25% 主模型的 `learned / match25` 相对 `rand25 / interval4 / s0=0` 的净收益；
     - 10% 专用模型（`u10`）的 `learned / match10` 是否显著拉开与 `rand10` 的差距。
2. **归档、文档同步与清理 GCP 资源**：
   - 将轻量证据归档至 `d:\Pub\Innovation\PCM3\benchmarks\evidence\pcm6v2_ground_s{1,2,2_u10}_l4_s0\`；
   - 更新 [Result.md](Result.md)（总览表 + 第 13 节）和 [ToDo.md](ToDo.md)，并提交本地 Git（含此前未提交的 `PCM6v2` 代码、`PCM6v2_Colab.ipynb`、`AI_HANDOFF.md`；**不暂存 `IMPROVE.md`**），待 GitHub 网络通畅后 `git push origin main`；
   - **确认用户已拷贝好 `.pth` 权重与 JSON 后，提醒用户删除 GCP 实例 `pcm6v2-l4`**（彻底停掉磁盘费）。
3. **主方案定稿后的论文收尾实验**（详见 [ToDo.md](ToDo.md) 第 5 节）：
   - 地面多随机种子复验（`seed 1, seed 2` 完整两阶段）；
   - 真实计算开销与推理延迟测速（`tools/profile_cost.py`）；
   - KITTI 跨数据集对照验证（按论文需要）。
