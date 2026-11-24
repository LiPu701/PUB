# Visual-Selective-VIO (ECCV 2022)

This repository contains the codes for [Efficient Deep Visual and Inertial Odometry with Adaptive Visual Modality Selection (ECCV '22)](https://arxiv.org/pdf/2205.06187.pdf). 

<img src="figures/figure.png" alt="overview" width="700"/> 

## 创新一消融

训练时，视觉和 IMU 编码特征各经过一个 64 维归一化投影。两路共同表征通过共享旋转头预测相对旋转，并按同一帧间区间对齐。位姿仍由 Baseline 的特征拼接和 LSTM 回归。

在本目录下执行。将数据路径指向转换为 KITTI 目录结构的 M2DGR-Plus / M3DGR 数据，将 FlowNet 文件路径替换为实际路径。

```powershell
$common = @(
  '--full_visual', '--data_dir', 'D:\data\data_ground',
  '--train_seq', 'm2_bridge2', 'm2_street1', 'm2_switch', 'm3_dynamic01', 'm3_shaturn01', 'm3_wheelfloat01',
  '--val_seq', 'm2_tree',
  '--pretrain_flownet', 'D:\weights\flownets_bn_EPE2.459.pth.tar',
  '--gpu_ids', '0', '--seed', '0'
)
python train.py @common --experiment_name baseline_full
python train.py @common --experiment_name motion_only --lambda_mot 1
python train.py @common --experiment_name align_only --lambda_align 0.001
python train.py @common --experiment_name innovation1 --lambda_mot 1 --lambda_align 0.001
```

两个损失权重的默认值均为零，示例值可在验证集上调整。训练日志记录位姿损失、两个辅助损失和共同表征的跨样本方差。使用各组同一训练轮次的权重做全视觉比较。训练入口的 `--val_seq` 用于验证，独立评估时用 `test.py --full_visual --val_seq <评估序列> --model <权重路径> --data_dir <数据路径>`。

## Data Preparation

The code in this repository is tested on KITTI Odometry dataset. The IMU data after pre-processing is provided under `data/imus`. To download the images and poses, please run

      $cd data
      $source data_prep.sh 

## IMU data format

The IMU data has 6 dimentions: 

1. acceleration in x, i.e. in direction of vehicle front (m/s^2)
2. acceleration in y, i.e. in direction of vehicle left (m/s^2)
3. acceleration in z, i.e. in direction of vehicle top (m/s^2)
4. angular rate around x (rad/s)
5. angular rate around y (rad/s)
6. angular rate around z (rad/s)

## Download pretrainined models

We provide two pretrained checkpoints `vf_512_if_256_3e-05.model` and `vf_512_if_256_5e-05.model` and two pretrained FlowNet models in [Link](https://drive.google.com/drive/folders/1KrxpvUV9Bn5SwUlrDKe76T2dqF1ooZyk). Please download them and place them under `pretrain_models` directory.

## Test the pretrained model

Example command:

      python test.py --data_dir './data' --model './pretrain_models/vf_512_if_256_5e-05.model' --gpu_ids '0' --experiment_name 'pretrained'

The figures and error records will be generated under `./results/pretrained/files` The estimated path (left), speed heatmap (middle) and decision heatmap (right) for path 07 is shown below: 

<img src="figures/07_path_2d.png" alt="path" height="230"/> <img src="figures/07_decision_smoothed.png" alt="path" height="230"/> <img src="figures/07_speed.png" alt="path" height="230"/>

## Reference

> Mingyu Yang, Yu Chen, Hun-Seok Kim, "Efficient Deep Visual and Inertial Odometry with Adaptive Visual Modality Selection"

    @article{yang2022efficient,
      title={Efficient Deep Visual and Inertial Odometry with Adaptive Visual Modality Selection},
      author={Yang, Mingyu and Chen, Yu and Kim, Hun-Seok},
      journal={arXiv preprint arXiv:2205.06187},
      year={2022}
    }
