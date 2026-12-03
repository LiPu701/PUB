# PCM-VIO 多任务交接文档（AI 执行指南）

- **交接生成时间**：2026-12-03 01:25 (Asia/Shanghai)
- **本地仓库根目录**：`D:\Pub`（主创新代码：`D:\Pub\Innovation\PCM3`，Baseline 对照代码：`D:\Pub\BaseLine\BaseLine_Code`）
- **远端训练服务器**：SSH 别名 `gpu-ly`
  - 代码目录：`/home/ubuntu/VIO/Innovation/PCM3`
  - 个人数据目录：`/home/ubuntu/dataset/lp`（3.9 TB 空闲）
  - Python 解释器：`/opt/anaconda3/bin/python`
  - 硬件环境：5× NVIDIA L40S (46 GB)，容器有效 CPU 配额约 3.3–4 核（单任务约 5.3 min/ep，双任务并行约 10 min/ep）

---

## 一、你的四项核心任务（按序/并行推进，全部完成后即停止）

1. **任务 1：等待 KITTI 数据选择性下载完成**
   - 本地后台任务正在从官方 AWS S3 选择性拉取 10 条序列左目 `image_2` 至 `D:\Pub\data_kitti\`。
2. **任务 2：SSH 上传 KITTI 至服务器 `/home/ubuntu/dataset/lp/KITTI`，校验无误后删除本地数据**
   - 上传至 `gpu-ly:/home/ubuntu/dataset/lp/KITTI`（禁止嵌套成 `KITTI/data_kitti/`）。
   - 更新软链 `/home/ubuntu/VIO/Innovation/PCM3/data/data_kitti -> /home/ubuntu/dataset/lp/KITTI`。
   - 运行远端 `tools/verify_data.py` 校验 `exit=0` 确认服务端数据 100% 齐全后，**再删除本地 `D:\Pub\data_kitti`**。
3. **任务 3：等待服务器 GPU 0 与 GPU 1 跑完并本地归档**
   - 等待 `pcm7_40_40_s2_gpu0`（GPU 0，seed 2）与 `pcm7_40_40_s1_gpu1`（GPU 1，seed 1）两项 Stage 2 训练 + 评测 + 诊断全部完成（`status.txt` 为 `exit=0 phase=complete`）。
   - 将 GPU 1（`seed 1` S1+S2）、GPU 0（`seed 2` S1+S2）以及已完成的 GPU 4（`pcm7_s2_from_6v2s1_gpu4_s0`）的结果拉回本地 `D:\Pub\Innovation\PCM3\benchmarks\evidence\`，并更新 `D:\Pub\Result.md` 与 `D:\Pub\ToDo.md`。
4. **任务 4：实现 `PCM7v2`（去 `1/dist²` 权重、保留 `win_drift`）并在 GPU 0 启动地面二阶段消融（不用等跑完）**
   - 修改本地代码与单元测试 → 本地/远端跑通 `pytest` → 在确认空闲的 **GPU 0** 上用 `tmux` 启动 `PCM7v2` 地面 Stage 2 消融训练 → 确认训练顺利起步（日志出现 `policy_dist_weight: false` 且跑过 `ep 0 iter 20` 有限 loss、GPU 0 显存正常）后，**立即停止追踪，并向用户汇报**，不等待训练完成。

---

## 二、硬性红线与 Shell / 环境注意事项

### 1. 绝对禁止事项
- **禁止触碰或恢复 `D:\Pub\IMPROVE.md`**：该文件已刻意删除，不要创建或恢复。
- **禁止触碰他人数据目录**：远端 `/home/ubuntu/dataset/` 下只允许操作 `/home/ubuntu/dataset/lp/`。
- **禁止未经授权提交/推送 Git**：除非用户明确要求，不要执行 `git commit` 或 `git push`。
- **严格单卡 GPU 隔离**：在 `gpu-ly` 上运行任何训练或评测脚本，必须设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<物理GPU号>` 且 CLI 传 `--gpu 0`。启动前务必先跑 `nvidia-smi` 确认目标卡空闲（注：截至交接时 GPU 2/3/4 均有其他用户或历史进程显存占用，仅等 GPU 0/1 跑完释放后使用 GPU 0）。

### 2. Shell 与网络注意点
- **本地 Shell 为 Windows PowerShell 5.1**：不要使用 `&&` / `||`，改用 `;` 并检查 `$LASTEXITCODE`；不要使用 Linux 的 `head`/`tail`/`grep`/`rm -rf`。
- **PowerShell → SSH 传脚本防坑**：向 `ssh gpu-ly bash -s` 管道传多行脚本时务必剥离 `\r`（CRLF → LF），且不要在 PowerShell 双引号字符串内裸写远端管道 `|` 或未转义双引号。
- **网络限制**：`gpu-ly` 无法直连 `s3.eu-central-1.amazonaws.com:443`（超时），这也是 KITTI 必须在本地通过 HTTP Range 拉取后再 `tar | ssh` 上传的原因。

---

## 三、研究背景与代码现状

### 1. 模型与实验演进脉络
- `PCM3 -> PCM4 -> PCM5`（引入 `RiskBucketPolicy` 累积风险桶与 `policy_rel_drift=True`）`-> PCM6 / PCM6v2`（解耦门控 `L_gain / L_gate` + `gate_a_min=2.5` + `est_lr_after_freeze=True`）`-> PCM7`（移除无效且增噪的 `U_pose0`，策略改用纯 `motion_only` 3 维无量纲输入 `[||rot||, ||trans||, p_still]`）。

### 2. 为什么需要 `PCM7v2`（二阶段去除 `1/dist²` 权重消融）
在 `D:\Pub\Innovation\PCM3\crvio\losses.py` 第 50–63 行的 `stage2_loss` 中，`policy_rel_drift=True` 把两件事捆在了一起：
1. **窗口路程倒数平方倍率 `weight`**：
   ```python
   dist = window_gt[..., 3:].norm(dim=-1).sum(dim=1).clamp_min(opt.policy_dist_floor)
   weight = ((steps * opt.b_d) / dist).clamp(max=5.0).square()
   select = (weight[:, None] * selected_loss[:, k:]).mean()
   ...
   win_drift = (weight * drift / steps).mean()
   ```
2. **窗口终点累计漂移损失 `win_drift`**（惩罚 9 步误差向量和的平方，抓同向系统漂移）。

- **问题根源**：`1/dist²` 在地面速度范围窄（`0.4–1.0 m/s`）时倍率差约 4×，看似有效；但推广到 KITTI（`0–22 m/s`）时，慢速挪车窗会顶到 `5² = 25`，高速直行窗降到 `~0.11–0.15`，导致慢速窗与高速窗权重比高达 **170–200 倍**，且把不随速度缩小的 `100 * angle_MSE` 一并放大 25 倍，教出“慢速拼命看图、高速闭眼盲开”的反直觉策略。
- **学术公平原则**：不允许“地面开 `1/dist²`、KITTI 关 `1/dist²`”搞两套标准。因此需要做 **PCM7v2**：**在两个数据集上统一去掉 `1/dist²` 权重，但完整保留 `win_drift`**（该改动 **100% 仅影响 Stage 2 策略损失**，所有 Stage 1 权重可 100% 复用）。先在地面验证去掉 `1/dist²` 后表现如何。

### 3. 本地仓库当前未提交改动（`git status --short`）
- 修改：`Innovation/PCM3/crvio/config.py`、`crvio/vio.py`、`train_crvio.py`、`tools/benchmark.py`、`tests/test_pcm.py`、`tests/test_benchmark.py`、`Result.md`、`ToDo.md`（以及已删除 `IMPROVE.md`）。
- 未跟踪证据目录：`Innovation/PCM3/benchmarks/evidence/` 下新增 `pcm6v4_fast_gpu1_s0`、`pcm7_ground_s1_gpu4_s0`、`pcm7_ground_s2_gpu4_s0`、`pcm7_40_40_ground_s1_gpu4_s0`、`pcm7_40_40_ground_s2_gpu4_s0`；临时目录 `data_kitti/`、`gcp_upload/`。

---

## 四、各工作流截至交接时的实时进度（2026-12-03 01:25 CST）

### A. KITTI 选择性下载与上传（本地任务 `task-911`）
- **下载脚本**：`C:\Users\李菩\.gemini\antigravity\brain\f702de4c-9ba2-439c-ab15-a455b131fa29\scratch\fetch_kitti_selective.py`（支持 100% 断点续传，只下载 10 条指定序列 `00,01,02,04,05,06,07,08,09,10` 的左目 `image_2`，共 `22,400` PNG / `16.98 GiB`；`imus/*.mat` 与 `poses/*.txt` 已提取在 `D:\Pub\data_kitti\`）。
- **任务日志**：`C:\Users\李菩\.gemini\antigravity\brain\f702de4c-9ba2-439c-ab15-a455b131fa29\.system_generated\tasks\task-911.log`
- **01:23 最新进度**：`14,563 / 22,400` 文件（`11.14 / 16.98 GiB`，`3.52 MB/s`，预计 ~01:55 下完，随后该脚本链会跑 `verify_data.py` 并通过 `tar | ssh` 上传）。
- **⚠️ 关键注意点**：原 `task-911` 命令链中写的远端上传目录是 `/home/ubuntu/dataset/lp/data_kitti`，且**不会删本地 `D:\Pub\data_kitti`**！你接手后必须先检查其状态再做后续收尾（见下文任务 1/2 步骤）。

### B. 服务器端 `PCM7` 训练与已完成待归档实验（`gpu-ly`）

| 实验 / 进程 | `tmux` 会话 | 物理 GPU | 截至 01:25 状态 | 结果与总控路径（相对 `/home/ubuntu/VIO/Innovation/PCM3`） |
| --- | --- | --- | --- | --- |
| `PCM6v2 S1 -> PCM7 S2` (seed 0) | 已结束 | GPU 4 | **已完成待本地归档** (`2026-12-02T20:21:31+08:00 exit=0 phase=complete`)<br>`full 5.42%`, `rand25 8.04%`, `interval4 7.14%`, `learned 7.05±0.25% @ 29.59%`, `match25 7.52% @ 24.46%` (3/4 序列胜 `interval4`), `match10 9.71% @ 9.22%` | `results/pcm7_s2_from_6v2s1_gpu4_s0/`<br>`results/pcm7_s2_from_6v2s1_gpu4_s0_benchmark/` |
| `PCM7 40+40` (seed 1) | `pcm7_40_40_s1_gpu1` | GPU 1 | **S1 已完** (`full=6.19%`, `rand25=9.12%`, `rand0=19.40%`, 历史最佳 S1)<br>**S2 运行中**：`ep 30 / 39`（预计 ~04:00 AM 连带 benchmark/diag 全完） | 总控：`results/pcm7_40_40_ground_full_gpu1_s1/`<br>S1：`results/pcm7_40_40_ground_s1_gpu1_s1{,_benchmark}/`<br>S2：`results/pcm7_40_40_ground_s2_gpu1_s1{,_benchmark}/` |
| `PCM7 40+40` (seed 2) | `pcm7_40_40_s2_gpu0` | GPU 0 | **S1 已完** (`full=8.53%`, `rand25=11.20%`, `rand0=17.71%`)<br>**S2 运行中**：`ep 30 / 39`（预计 ~04:00 AM 连带 benchmark/diag 全完） | 总控：`results/pcm7_40_40_ground_full_gpu0_s2/`<br>S1：`results/pcm7_40_40_ground_s1_gpu0_s2{,_benchmark}/`<br>S2：`results/pcm7_40_40_ground_s2_gpu0_s2{,_benchmark}/` |

---

## 五、四项任务详细操作手册

### 任务 1 & 任务 2：KITTI 下载 → 上传 `/home/ubuntu/dataset/lp/KITTI` → 校验 → 删本地

1. **检查原后台任务 `task-911` 是否仍在运行**（切勿重复开启两个下载进程）：
   ```powershell
   Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId, CommandLine
   Get-Content -Tail 15 "C:\Users\李菩\.gemini\antigravity\brain\f702de4c-9ba2-439c-ab15-a455b131fa29\.system_generated\tasks\task-911.log"
   ```
   - 若正在跑：等待它跑完。注意查看日志末尾是停在了上传完成，还是中途断线。
   - 若已中途退出：用以下断点续传命令补齐剩余 PNG 并删临时索引：
     ```powershell
     python "C:\Users\李菩\.gemini\antigravity\brain\f702de4c-9ba2-439c-ab15-a455b131fa29\scratch\fetch_kitti_selective.py" --workers 12
     if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
     Remove-Item -Force -ErrorAction SilentlyContinue "D:\Pub\data_kitti\.kitti_zip_index.json"
     python "D:\Pub\Innovation\PCM3\tools\verify_data.py" --data-dir "D:\Pub\data_kitti" --manifest "D:\Pub\Innovation\PCM3\benchmarks\data\kitti.json"
     ```

2. **确保服务器端落盘在 `/home/ubuntu/dataset/lp/KITTI` 并校验齐全**：
   - **情况 A（如果 `task-911` 已经把数据传到了 `/home/ubuntu/dataset/lp/data_kitti`）**：
     登录服务器直接重命名为 `/home/ubuntu/dataset/lp/KITTI`、重建软链并验证：
     ```bash
     ssh gpu-ly 'set -euo pipefail
       if [ -d /home/ubuntu/dataset/lp/data_kitti ] && [ ! -e /home/ubuntu/dataset/lp/KITTI ]; then
         mv /home/ubuntu/dataset/lp/data_kitti /home/ubuntu/dataset/lp/KITTI
       fi
       ln -sfn /home/ubuntu/dataset/lp/KITTI /home/ubuntu/VIO/Innovation/PCM3/data/data_kitti
       /opt/anaconda3/bin/python /home/ubuntu/VIO/Innovation/PCM3/tools/verify_data.py --data-dir /home/ubuntu/dataset/lp/KITTI --manifest /home/ubuntu/VIO/Innovation/PCM3/benchmarks/data/kitti.json
       /opt/anaconda3/bin/python /home/ubuntu/VIO/Innovation/PCM3/tools/verify_data.py --data-dir /home/ubuntu/VIO/Innovation/PCM3/data/data_kitti --manifest /home/ubuntu/VIO/Innovation/PCM3/benchmarks/data/kitti.json'
     ```
   - **情况 B（如果还没上传或传了一半失败）**：
     本地校验通过、且清理掉 `D:\Pub\data_kitti\.kitti_zip_index.json` 后，用 `tar | ssh` 直接流式解包进 `/home/ubuntu/dataset/lp/KITTI`（注意用 `--strip-components=1` 防止出现 `KITTI/data_kitti/` 嵌套）：
     ```powershell
     tar -cf - -C "D:\Pub" data_kitti | ssh gpu-ly "set -euo pipefail; mkdir -p /home/ubuntu/dataset/lp/KITTI; tar -xf - -C /home/ubuntu/dataset/lp/KITTI --strip-components=1; ln -sfn /home/ubuntu/dataset/lp/KITTI /home/ubuntu/VIO/Innovation/PCM3/data/data_kitti; /opt/anaconda3/bin/python /home/ubuntu/VIO/Innovation/PCM3/tools/verify_data.py --data-dir /home/ubuntu/dataset/lp/KITTI --manifest /home/ubuntu/VIO/Innovation/PCM3/benchmarks/data/kitti.json"
     ```
   - **额外核对**：确认 `/home/ubuntu/dataset/lp/KITTI` 下直接包含 `sequences/`、`imus/`、`poses/`，且无多余 `data_kitti` 嵌套或 `.kitti_zip_index.json` 残留。

3. **确认远端 `verify_data.py` 两次校验均返回 `exit 0` 后，删除本地 `D:\Pub\data_kitti`**：
   ```powershell
   Remove-Item -Recurse -Force "D:\Pub\data_kitti"
   ```
   （如未先确认远端校验成功，**严禁删除本地数据**！）

---

### 任务 3：等待 GPU 0 与 GPU 1 跑完后归档

1. **监控完成状态**：
   ```bash
   ssh gpu-ly 'cat /home/ubuntu/VIO/Innovation/PCM3/results/pcm7_40_40_ground_full_gpu1_s1/status.txt 2>&1; echo "---"; cat /home/ubuntu/VIO/Innovation/PCM3/results/pcm7_40_40_ground_full_gpu0_s2/status.txt 2>&1; echo "---"; tail -n 5 /home/ubuntu/VIO/Innovation/PCM3/results/pcm7_40_40_ground_s2_gpu1_s1/train.log; echo "---"; tail -n 5 /home/ubuntu/VIO/Innovation/PCM3/results/pcm7_40_40_ground_s2_gpu0_s2/train.log; echo "---"; tmux ls'
   ```
   等待两份总控 `status.txt` 均显示 `pipeline exit=0 phase=complete`，且对应的 `tmux` 会话结束。若期间发生意外中断，`train_crvio.py` 支持 `--resume`（保持原 epoch 数与原命令行），先查 `pipeline.log` 再恢复。

2. **拉回归档文件到本地 `D:\Pub\Innovation\PCM3\benchmarks\evidence\`**：
   归档目录规范如下（先检查每个目录下实际生成了哪些 JSON/txt/sh 文件，不留空壳）：
   - `pcm7_s2_from_6v2s1_gpu4_s0/`：拉取 `status.txt`、`launch.sh`、`diag_last.json`、`call_gaps.json`、`*_benchmark/summary.json`、`*_benchmark/manifest.json`。
   - `pcm7_40_40_ground_s1_gpu1_s1/`：拉取 `diag_last.json`、`pcm7_40_40_ground_s1_gpu1_s1_benchmark/summary.json`、`manifest.json`。
   - `pcm7_40_40_ground_s2_gpu1_s1/`：拉取 `results/pcm7_40_40_ground_full_gpu1_s1/{status.txt,launch.sh}`、`diag_last.json`、`call_gaps.json`、`pcm7_40_40_ground_s2_gpu1_s1_benchmark/{summary.json,manifest.json}`。
   - `pcm7_40_40_ground_s1_gpu0_s2/`：拉取 `diag_last.json`、`pcm7_40_40_ground_s1_gpu0_s2_benchmark/{summary.json,manifest.json}`。
   - `pcm7_40_40_ground_s2_gpu0_s2/`：拉取 `results/pcm7_40_40_ground_full_gpu0_s2/{status.txt,launch.sh}`、`diag_last.json`、`call_gaps.json`、`pcm7_40_40_ground_s2_gpu0_s2_benchmark/{summary.json,manifest.json}`。

3. **更新文档 `D:\Pub\Result.md` 与 `D:\Pub\ToDo.md`**：
   - 先用 `read_file` 查看 `D:\Pub\Result.md` 末尾（约第 650–793 行，第 16–17 节）和 `D:\Pub\ToDo.md` 全文，遵循现有排版格式追加新节，**避免重复或覆盖已有章节**：
     - 补充 `PCM6v2 S1 -> PCM7 S2 (seed 0)` 实测结果（`pcm7_s2_from_6v2s1_gpu4_s0`）；
     - 补全 `PCM7 40+40` 三训练种子（`seed 0 / 1 / 2`）的一阶段与二阶段逐项对比表，并给出**跨 3 训练种子的 `mean ± std`**（`full`、`rand25`、`interval4`、`learned`、`match25`、`match10`）；
     - 更新 `ToDo.md` 中的完成状态与下一步计划（加入 `PCM7v2` 消融和 KITTI 数据已就绪状态）。

---

### 任务 4：实现 `PCM7v2`（去 `1/dist²` 消融）并在 GPU 0 启动地面二阶段训练

> 前提：确认 Task 3 中的 GPU 0（`pcm7_40_40_s2_gpu0`）已完全退出、`nvidia-smi -i 0` 显存清空。

#### 4.1 精确代码改动（仅 4 个文件，保持旧 checkpoint 100% 向后兼容）

1. **`D:\Pub\Innovation\PCM3\crvio\config.py`**
   - 在 `PRESETS['PCM7']` 后新增：
     ```python
     PRESETS['PCM7v2'] = dict(
         PRESETS['PCM7'],
         policy_dist_weight=False,
     )
     ```
     （注意：`pcm_version` 仍保持 `7`，这样可直接复用 `tools/benchmark.py` 与 `PCM7` S1 checkpoint，无需改模型结构。）
   - 在 `CKPT_DEFAULTS` 中加入：`policy_dist_weight=True,`（保证旧 `PCM5/6/6v2/6v3/6v4/7` checkpoint 加载时默认行为完全不变）。
   - 在 `build_parser()`（`--policy_rel_drift` 附近）加入 CLI 开关：
     ```python
     p.add_argument('--policy_dist_weight', type=str2bool, default=None,
                    help='scale policy_rel_drift losses by ((steps*b_d)/dist)^2; false keeps win_drift without 1/dist^2')
     ```

2. **`D:\Pub\Innovation\PCM3\crvio\losses.py`（`stage2_loss` 第 50–63 行）**
   - 保持 `policy_rel_drift=True` 仍算 `window_gt` 和 `win_drift`，仅用 `policy_dist_weight` 控制是否乘 `1/dist²` 权重：
     ```python
     if getattr(opt, 'policy_rel_drift', False):
         window_gt = gt[:, k:].detach()
         steps = window_gt.shape[1]
         if getattr(opt, 'policy_dist_weight', True):
             dist = window_gt[..., 3:].norm(dim=-1).sum(dim=1).clamp_min(opt.policy_dist_floor)
             weight = ((steps * opt.b_d) / dist).clamp(max=5.0).square()
         else:
             weight = window_gt.new_ones(window_gt.shape[0])
         select = (weight[:, None] * selected_loss[:, k:]).mean()

         call = a[:, k:, None]
         selected_pose = (1.0 - call) * out['pose0'][:, k:].detach() + call * out['pose1'][:, k:].detach()
         error = (selected_pose - window_gt).sum(dim=1).square()
         drift = ANGLE_WEIGHT * error[:, :3].mean(dim=-1) + error[:, 3:].mean(dim=-1)
         win_drift = (weight * drift / steps).mean()
         terms = {'select': select, 'win_drift': win_drift, 'pose': pose_task}
         task = pose_task + (select + opt.lambda_win_drift * win_drift)
     ```

3. **`D:\Pub\Innovation\PCM3\train_crvio.py`（第 208 行顺带防截断修复）**
   - 将：
     ```python
     opt.lambda_c = float(min(max(opt.lambda_c * math.exp(opt.lambda_c_lr * gap), 1e-7), 1e-1))
     ```
     放宽上限为 `10.0`（地面实际仅 `~4e-5`，地面训练逐位等价；为后续 KITTI 消除尺度截断隐患）。

4. **`D:\Pub\Innovation\PCM3\tests\test_pcm.py`**
   - 新增单测 `test_pcm7v2_no_dist_weight_invariants`：
     - 验证 `apply_preset` 解析 `--preset PCM7v2` 得到 `pcm_version=7`、`policy_rel_drift=True`、`policy_dist_weight=False`、`policy_input_mode='motion_only'`。
     - 验证 `stage2_loss` 在 `PCM7v2` 下：构造两批 `gt`（慢速 vs 10× 快速平移，保持相对 `pose0/pose1` 误差分布相同），验证 `select` 与 `win_drift` 不再受 `1/dist²` 放大影响（快慢样本对策略参数梯度比 ≈ 1，而非 `PCM7` 的 `clamp(max=5)^2 = 25×` 差异）；并验证 `win_drift` 仍在提供有效策略梯度；同时验证 `PCM7` 默认行为保持不变。

#### 4.2 测试与同步到 `gpu-ly`
- 本地先跑 targeted `pytest`（覆盖 `tests/test_pcm.py` 与 `tests/test_benchmark.py`）：
  ```powershell
  python -m pytest "d:\Pub\Innovation\PCM3\tests\test_pcm.py" "d:\Pub\Innovation\PCM3\tests\test_benchmark.py" -v
  ```
- 全部通过后同步修改的 4 个文件到远端并在远端再跑一遍相同测试：
  ```powershell
  scp "d:\Pub\Innovation\PCM3\crvio\config.py" gpu-ly:/home/ubuntu/VIO/Innovation/PCM3/crvio/config.py
  scp "d:\Pub\Innovation\PCM3\crvio\losses.py" gpu-ly:/home/ubuntu/VIO/Innovation/PCM3/crvio/losses.py
  scp "d:\Pub\Innovation\PCM3\train_crvio.py" gpu-ly:/home/ubuntu/VIO/Innovation/PCM3/train_crvio.py
  scp "d:\Pub\Innovation\PCM3\tests\test_pcm.py" gpu-ly:/home/ubuntu/VIO/Innovation/PCM3/tests/test_pcm.py
  ssh gpu-ly 'cd /home/ubuntu/VIO/Innovation/PCM3 && unset PYTHONPATH && /opt/anaconda3/bin/python -m pytest tests/test_pcm.py tests/test_benchmark.py -v'
  ```

#### 4.3 在 GPU 0 启动 `PCM7v2` 地面 Stage 2 消融（不等待跑完）
- **配对起点推荐**：使用 **`pcm7_40_40_ground_s1_gpu1_s1`（`PCM7 S1 seed 1`，`full=6.19%` 最强单阶段底盘）+ `--seed 1`**，实验名为 **`pcm7v2_s2_from_7s1_gpu0_s1`**。
  - 理由：与已经跑在 GPU 1 上的 **`pcm7_40_40_ground_s2_gpu1_s1`** 共享完全同一个 `S1` 权重、同一 `--seed 1` 和同一超参，唯一自变量就是 `policy_dist_weight: True -> False`（去掉 `1/dist²`），构成最干净的严格控制变量配对消融。
- 在 `gpu-ly` 写好 `results/pcm7v2_s2_from_7s1_gpu0_s1/launch.sh`（严格参考上面 GPU 4 的模板），核心命令行如下：
  ```bash
  export TZ=Asia/Shanghai
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export VIO_SEG_LENGTHS=5,10,15,20 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg PYTHONUNBUFFERED=1
  unset PYTHONPATH

  /opt/anaconda3/bin/python train_crvio.py --preset PCM7v2 --stage 2 \
      --pretrain results/pcm7_40_40_ground_s1_gpu1_s1/checkpoints/stage1_last.pth \
      --data_dir ./data/data_ground --img_cache cache/ground_256x512 --dt 0.0666667 --seq_len 11 \
      --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
      --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
      --epochs_stage2 40 --lr_policy 1e-4 --lr_est 1e-5 --freeze_est_epochs 10 \
      --target_usage 0.25 --stage2_freeze_visual true \
      --workers 8 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 1 \
      --visual_types noise photometric occlusion blur blank \
      --experiment_name pcm7v2_s2_from_7s1_gpu0_s1 \
      > results/pcm7v2_s2_from_7s1_gpu0_s1/train.stdout.log 2>&1
  ```
  （`launch.sh` 后半段照常接 `tools/benchmark.py --dataset ground --include-policy --extra-match 10`、`tools/call_gaps.py` 和 `tools/pcm_diag.py`，并带 `status.txt` trap。）
- 在 `tmux` 中后台启动：
  ```bash
  tmux new-session -d -s pcm7v2_s2_gpu0 "bash /home/ubuntu/VIO/Innovation/PCM3/results/pcm7v2_s2_from_7s1_gpu0_s1/launch.sh"
  ```
- **启动验收标准（达标后立即停止，不要等训练跑完）**：
  1. `results/pcm7v2_s2_from_7s1_gpu0_s1/train.log` 中出现 `"policy_dist_weight": false`、`"policy_rel_drift": true`、`"freeze_est_epochs": 10`。
  2. 日志成功推进到 `ep 0 iter 20/486` 或更后，所有 loss (`select`、`win_drift`、`total`) 均为有限值。
  3. `nvidia-smi -i 0` 确认训练进程稳步占用 GPU 0 显存并计算，且只有该任务占用 GPU 0。
  4. **验收通过后立刻停止并向用户汇报全部 4 项任务的完成情况与实测输出。**
