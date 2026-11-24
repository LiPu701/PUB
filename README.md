# README.md
> Attention：Do not send optional commentary!
## Introduction
这是基于Baseline论文，希望做出改进并发表新论文的工作。Baseline的论文与代码见：

```BaseLine\BaseLine_Article```，

```BaseLine\BaseLine_Code```

我们的改进总指导方案参考：```Innovation.pdf```，注意这只是一个指导性的意见，不期望能实现改进方案中的所有内容，而是希望通过实验得到其中最有效的组合以达到最好的效果。

```Innovation\PCM3```是学长在已有的指导意见下的一版代码，这版代码已经完成了第一阶段训练，我已经了解了其大致的思路，可以作为一个未来的演进方向



## Server

> Attention：```服务器使用注意事项v1.pdf```是服务器的使用指南，你一定先读一遍再去连接服务器

服务器连接方法：

ssh ubuntu@10.15.198.200 -p 8419  

密码：liyan

每次开展实验前先使用10.15.198.200:3000这个端口查看设备的gpu的具体使用情况

> Attention：每次实验仅允许调用一张GPU

ssh -p 8419 ubuntu@10.15.198.200 nvidia-smi可以查看GPU占用

命令行一键操作（已免密）：

登录服务器：ssh gpu-ly

查 GPU 占用：ssh gpu-ly nvidia-smi

上传文件：scp -r <本地路径>  gpu-ly:<远程路径>

> Attention:所有的训练均需要在tmux中运行，避免训练的中断

## Data

数据在服务器端存储于```/home/ubuntu/dataset/lp```，代码存储于```/home/ubuntu/VIO```

用M2DGR-Plus 和 M3DGR作为数据集

- 训练集：m2_bridge2、m2_street1、m2_switch，m3_dynamic01、m3_shaturn01、m3_wheelfloat01

- 验证集：m2_tree

- 主表测试集：m2_building2、m2_street2、m3_varyingillu01

- 压力测试集：m3_occlusion01

模型衡量指标：

- t_rel（%）：分段累计轨迹平移漂移 / 段长 × 100（核心主指标；地面固定段长 5, 10, 15, 20 m，步长 10 帧，不做 Sim(3) 或尺度对齐）。

  
- r_rel（°/100m）：分段累计旋转漂移 / 段长（单位是度/百米，不是百分比）。

  
- t_rmse（m） / r_rmse（°）：逐帧区间的相对平移/欧拉角 RMSE（非全局 ATE）。

  
- usage（%）：实际调用视觉编码器的帧比例（含首帧强制调用）。

## Task

我想先得到未来的优化和探索方向，我目前有几个方向：

- 复现Baseline代码，看看其在M2DGR-Plus 和 M3DGR中的表现如何
  
- 完成Innovation\PCM3的二阶段训练，并通过调整参数逐渐优化其训练效果

- 搭建完全符合```Innovation.pdf```的代码，并遵照其训练指南得到实验结果


