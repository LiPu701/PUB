# AI 交接文档（AI_HANDOFF.md）

> 交接日期：2026-11-24
> 本文件面向接手此工作区的下一个 AI，汇总环境、服务器、数据、已完成修改与现有实验状态；具体下一步任务以用户口头指令为准。

---

## 1. 必须遵守的硬性规范

1. **沟通风格**（见 `README.md`）：`Do not send optional commentary!`，保持简洁直接，不发多余客套或废话。
2. **服务器规范**（见 `README.md` 与 `服务器使用注意事项v1.pdf`）：
   - **每次实验严格仅限使用 1 张 GPU**：务必同时设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<物理卡号>`（代码内传 `--gpu_ids 0` 或 `--gpu 0`）。
   - **开跑前必须确认空闲卡**：让用户核对 `http://10.15.198.200:3000`（Grafana 宿主机监控，能看近 30 分钟趋势与容器归属）并结合 `ssh gpu-ly nvidia-smi`。
   - **所有训练必须在 `tmux` 中运行**，防止 SSH 断开或用户本机关机导致中断。
   - **严禁触碰 `/home/ubuntu/dataset/` 中其他人的文件夹**：个人数据仅操作 `/home/ubuntu/dataset/lp/`。
3. **修改边界**：如非用户明确要求改变训练配方/模型，不得随意改动基线模型数学逻辑。

---

## 2. 服务器与本地环境状态

### 2.1 SSH 与可视化连接（已全部配好且免密）
- **本机 SSH 配置**：`C:\Users\李菩\.ssh\config`，别名 **`gpu-ly`** → `ubuntu@10.15.198.200:8419`（公钥已写入远端 `~/.ssh/authorized_keys`，`ssh -o BatchMode=yes gpu-ly` 可直接免密执行）。
- **常用本地命令**：
  - 登录：`ssh gpu-ly`
  - 查卡：`ssh gpu-ly nvidia-smi`
  - 同步文件：`scp <本地路径> gpu-ly:<远端路径>`（PowerShell 传脚本给远端 bash 执行时注意用 `tr -d '\r' | bash -s` 去 CRLF）
- **VS Code Remote-SSH**：已安装 `ms-vscode-remote.remote-ssh` 插件并在 `settings.json` 预设 `"gpu-ly": "linux"`。

### 2.2 服务器硬件与软件环境（LXD 容器 `ly`）
| 项目 | 实测配置 |
| :--- | :--- |
| 系统 | Ubuntu 22.04.5 LTS（Kernel `5.4.0-216-generic`） |
| CPU / 内存 | Xeon Platinum 8352V（容器限 96 核）/ 503 GiB RAM |
| GPU | 5 × NVIDIA L40S（46,068 MiB/卡，Driver 580.126.09，最高支持 CUDA 13.0） |
| CUDA Toolkit | `/usr/local/cuda-12.1`（`nvcc 12.1.105`，另装有 11.3/11.7/12.6） |
| 磁盘空间 | 容器 `/` 可用 ~8.5 TB；共享数据盘 `/home/ubuntu/dataset` 可用 ~2.8 TB |
| Python 环境 | 共享 `/opt/anaconda3/bin/python`（Python 3.12、**PyTorch 2.6.0+cu124**、`torchvision`、`scipy`、`PIL`、`matplotlib`、`tqdm`）+ 容器用户目录 `~/.local` 已补装 **`path==17.1.1`** 与 **`pytest==9.1.1`**（运行脚本前建议 `unset PYTHONPATH`，设置 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg`） |
| 代理状态 | 容器内 `mihomo` 节点当前外网 SSL 报 `unexpected eof`，pip 安装请走国内镜像（如清华源 `-i https://pypi.tuna.tsinghua.edu.cn/simple`） |
| 会话工具 | 已预装 `/usr/bin/tmux`、`screen`、`git` |

---

## 3. 文件与数据目录映射（本地 ↔ 服务器）

| 内容 | 本地路径 | 服务器路径 | 状态 |
| :--- | :--- | :--- | :--- |
| 项目总说明 | `d:\Pub\README.md` | `/home/ubuntu/VIO/README.md` | 已同步 |
| 实验结果记录 | `d:\Pub\Result.md` | `/home/ubuntu/VIO/Result.md` | 已同步 |
| 本交接文档 | `d:\Pub\AI_HANDOFF.md` | `/home/ubuntu/VIO/AI_HANDOFF.md` | 已同步 |
| Baseline 论文与代码 | `d:\Pub\BaseLine\` | `/home/ubuntu/VIO/BaseLine/` | 已适配地面数据并同步 |
| 改进指导文档 | `d:\Pub\Innovation\Innovation_Guidelines.pdf` & `Plan.md` | `/home/ubuntu/VIO/Innovation/` | 已同步（尚未深入拆解实现） |
| 改进代码 1 | `d:\Pub\Innovation\Baseline_withInnovation1\` | `/home/ubuntu/VIO/Innovation/Baseline_withInnovation1/` | 已同步 |
| 学长 PCM3 代码 | `d:\Pub\Innovation\PCM3\` | `/home/ubuntu/VIO/Innovation/PCM3/` | 已同步 |
| **地面数据集（已解压校验）** | — | `/home/ubuntu/dataset/lp/data_ground/` | 已从 `data_ground.tar`（4.7 GB，保留备份）解压，通过 `PCM3/tools/verify_data.py` 全部 11 条序列 SHA256 校验 |
| **FlowNet 预训练权重** | — | `/home/ubuntu/VIO/Innovation/PCM3/pretrain_models/flownets_bn_EPE2.459.pth.tar` | 148 MB，PyTorch checkpoint（**勿解压**） |
| **PCM3 一阶段权重** | — | `/home/ubuntu/VIO/Innovation/PCM3/checkpoints/pcm3_g/stage1_last.pth` | 773 MB（seed 0, 40 ep） |

**已创建的便捷软链接（服务器）**：
- `data/data_ground -> /home/ubuntu/dataset/lp/data_ground`（在 `PCM3`、`BaseLine_Code`、`Baseline_withInnovation1` 三个项目下均已建立）
- `pretrain_models/flownets_bn_EPE2.459.pth.tar`（已从 `PCM3` 软链至 `BaseLine_Code` 与 `Baseline_withInnovation1`）

---

## 4. 已完成的代码审计与修改

### 4.1 `BaseLine/BaseLine_Code` 论文核对结论
- 确认为 ECCV 2022 *Visual-Selective-VIO* 官方代码。
- 代码与论文的 5 处固有差异已记录：惩罚项对 9 步求和而 MSE 对 3 维求平均；推理未真正跳过视觉编码且走 `gumbel-softmax`；策略输入做了 `p_in.detach()`；原版 `--weighted` 漏传；`Encoder.__init__` 推导尺寸把 W/H 写反。

### 4.2 对 `BaseLine/BaseLine_Code` 已实施的修改（本地与服务器已同步）
严格遵守“**不改动训练数值结果，仅优化业务逻辑与地面数据适配**”：
- **未改动**：`model.py`、`dataset/KITTI_dataset.py`、`utils/custom_transform.py`（模型结构、损失函数、Adam、40/40/20 学习率调度与论文原版完全一致）。
- **`train.py`**：
  - `--train_seq` / `--val_seq` 由 `type=list` 修复为 `nargs='+'`，默认对齐地面 6 训 / `m2_tree` 验，`--data_dir` 默认 `./data/data_ground`。
  - 新增 `--seg_lengths`（默认读 `VIO_SEG_LENGTHS`，否则 `[5, 10, 15, 20]` m）。
  - 存盘优化：默认存 `last.pth`、`warmup_last.pth`、`joint_last.pth`、`fine_last.pth`、`best.pth`（按 `m2_tree` 选）及 `resume_state.pth`（支持 `--resume`），输出 `options.json`。
  - 验证评估前后备份/恢复 RNG 状态；兼容 PyTorch 2.6 `weights_only=False`；补传 `weighted=args.weighted`（默认 `False`）。
- **`test.py`**：
  - 默认评估 4 条地面测试序列（主表 3 条 + 遮挡压力 1 条），默认 `--mode matrix` 跑 `full / rand0 / rand10 / rand25 / rand50 / policy`（多随机种子），按 PCM3 口径分组汇总并输出 `metrics.json`。
- **`utils/kitti_eval.py` & `utils/utils.py`**：支持可配置段长 `resolve_seg_lengths`，修复短序列空分段除零与常量热力图 colorbar 边界。

---

## 5. 当前实验状态与核心结论

1. **已完成实验**：`baseline_ground_l3e5`（原论文配方 + `Lambda=3e-5` + `seed=0`，物理 GPU 1，100 epoch 训练 + `last.pth` 与 `best.pth` 完整矩阵评测）。
   - **完整数据与逐序列结果**见 `Result.md`。
   - **核心发现**：原版 Baseline 在地面数据集上出现**视觉模态完全归零坍缩**（Warmup 第 39 轮 `conv1–conv6` 和 `visual_head` 全部变为精确的 `0.00000000`，最终全模式 `Primary t_rel = 27.34%`，`policy usage = 0.94%`），根因为：① 地面 15 Hz 平移损失极小（仅占总损失 6.3%），被旋转项与 IMU 捷径淹没；② 耦合 `Adam(lr=5e-4, weight_decay=5e-6)` 在微弱梯度下分子分母约掉，每步以满额 `-lr` 将视觉权重剃零；③ `Lambda=3e-5` 远大于地面单步视觉收益（`~6e-6`）。
   - **遗留 `tmux` 会话**：服务器上 `baseline_l3e5` 会话已完成任务并停在交互 shell，不占 GPU，随时可 `tmux kill-session -t baseline_l3e5` 清理。
2. **尚未开始的工作（等待用户指定）**：
   - 修复 Baseline 的坍缩问题以获得健康强基线（例如换 `AdamW`、调整尺度/重标 `Lambda`，或使用 `PCM3/train.py` 的 B0 统一配方）。
   - 复现 `Innovation/PCM3` 的一阶段 `stage1_last.pth` 基准（`tools/benchmark.py` + `tools/pcm_diag.py`）、重建 `cache/ground_256x512` 图像缓存，并推进 PCM3 二阶段策略训练与调优（注意 `PCM3` 已知问题：冻结图像 `pi_trans=0.995` 门控失效、方差-误差 Spearman 仅 0.165、低调用率退化，详见 `Innovation/PCM3/docs/HANDOFF.md` 与 `PROGRESS.md`）。
   - 通读 `Innovation/Innovation_Guidelines.pdf` 与 `Innovation/Plan.md`，设计并搭建完整消融实验方案。
