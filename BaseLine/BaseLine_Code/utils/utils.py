"""位姿表示转换、轨迹累积、KITTI 误差计算和位姿文件读写工具。

本文件约定：
    六维位姿为 [ax, ay, az, tx, ty, tz]，前三项是绕 x/y/z 轴的欧拉角
    （弧度），后三项是平移（KITTI 数据中的单位为米）。
    欧拉角对应的旋转矩阵为 R = R_z(az) @ R_y(ay) @ R_x(ax)。
    齐次位姿矩阵的形状为 [4, 4]，左上角是旋转矩阵，最后一列前三项是平移，
    最后一行为 [0, 0, 0, 1]。除特别说明外，下列计算使用 NumPy 数组。
"""

import os
import glob
import numpy as np
import time
import scipy.io as sio
import torch
from PIL import Image
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import math
plt.switch_backend('agg')  # 使用非交互绘图后端，方便在没有显示窗口的环境中保存图片。

_EPS = np.finfo(float).eps * 4.0  # 判断欧拉角奇异位置时使用的浮点容差。

def isRotationMatrix(R):
    """检查 [3, 3] 矩阵是否近似正交，返回布尔值。

    通过 ||I - R.T @ R|| < 1e-6 判断，这是旋转矩阵需要满足的条件之一。
    当前实现未检查 det(R) 是否为 +1，因此也可能接受行列式为 -1 的反射矩阵。
    """
    Rt = np.transpose(R)
    shouldBeIdentity = np.dot(Rt, R)
    I = np.identity(3, dtype=R.dtype)
    n = np.linalg.norm(I - shouldBeIdentity)
    return n < 1e-6

def euler_from_matrix(matrix):
    """从旋转矩阵提取三个欧拉角，返回形状为 [3] 的数组，单位为弧度。

    输入可以是 [3, 3] 旋转矩阵，也可以是含左上角旋转块的 [4, 4] 位姿矩阵。
    输出顺序为 [ax, ay, az]，与 R_z(az) @ R_y(ay) @ R_x(ax) 的约定一致。
    当 ay 接近 +/-pi/2 时进入奇异情况，代码令 ax=0，再求对应的 az。
    """
    M = np.array(matrix, dtype=np.float64, copy=False)[:3, :3]
    cy = math.sqrt(M[0, 0] * M[0, 0] + M[1, 0] * M[1, 0])
    ay = math.atan2(-M[2, 0], cy)
    if ay < -math.pi / 2 + _EPS and ay > -math.pi / 2 - _EPS:  # y 轴欧拉角接近 -90 度。
        ax = 0
        az = math.atan2(-M[1, 2], -M[0, 2])
    elif ay < math.pi / 2 + _EPS and ay > math.pi / 2 - _EPS:
        ax = 0
        az = math.atan2(M[1, 2], M[0, 2])
    else:
        ax = math.atan2(M[2, 1], M[2, 2])
        az = math.atan2(M[1, 0], M[0, 0])
    return np.array([ax, ay, az])

def get_relative_pose(Rt1, Rt2):
    """计算两个 [4, 4] 位姿矩阵之间的相对变换，返回 [4, 4] 矩阵。

    两个输入应采用同一参考坐标系，计算公式为 Rt_rel = inv(Rt1) @ Rt2，
    因而满足 Rt2 = Rt1 @ Rt_rel；其中的相对平移在第一个位姿的局部坐标系中表达。
    本项目用它从真实位姿生成相对运动，也用于比较预测与真实的路段运动。
    """
    Rt1_inv = np.linalg.inv(Rt1)
    Rt_rel = Rt1_inv @ Rt2
    return Rt_rel

def get_relative_pose_6DoF(Rt1, Rt2):
    """将两个 [4, 4] 位姿之间的相对运动表示成六维向量，返回形状为 [6] 的数组。

    先求 inv(Rt1) @ Rt2，再将其中的旋转矩阵转换成三个欧拉角，拼接平移向量。
    输出顺序为 [ax, ay, az, tx, ty, tz]，旋转单位为弧度，平移单位为米。
    读取 KITTI 位姿文件时，对相邻两帧调用此函数，生成模型使用的真实相对位姿标签。
    """
    
    # 先计算完整的相对变换，再分别提取旋转部分和平移部分。
    Rt_rel = get_relative_pose(Rt1, Rt2)

    R_rel = Rt_rel[:3, :3]
    t_rel = Rt_rel[:3, 3]

    # 将相对旋转矩阵转换成三个欧拉角，与平移拼成六维标签。
    x, y, z = euler_from_matrix(R_rel)
    theta = [x, y, z]

    pose_rel = np.concatenate((theta, t_rel))
    return pose_rel

def rotationError(Rt1, Rt2):
    """计算两个 [4, 4] 位姿的旋转角度差，返回 [0, pi] 范围内的标量，单位为弧度。

    对相对变换的旋转块 R，使用 theta = arccos((trace(R) - 1) / 2)。
    返回的是轴角表示中的角度大小，没有返回旋转轴，也不是三个欧拉角。
    数据集构造时，两输入为片段首尾真实位姿，结果表示该片段的净转动幅度；
    评估时，两输入为预测和真实的路段相对位姿，结果表示旋转预测误差。
    """
    pose_error = get_relative_pose(Rt1, Rt2)
    a = pose_error[0, 0]
    b = pose_error[1, 1]
    c = pose_error[2, 2]
    d = 0.5 * (a + b + c - 1.0)
    return np.arccos(max(min(d, 1.0), -1.0))  # 限制 arccos 的输入范围，避免浮点误差越界。

def translationError(Rt1, Rt2):
    """计算两个 [4, 4] 位姿之间的平移差大小，返回标量，单位与输入平移一致（米）。

    先求 inv(Rt1) @ Rt2，再取其平移向量的三维欧氏范数。
    在 KITTI 路段评估中，输入是同一路段的预测相对变换和真实相对变换，
    此结果随后除以路段长度，得到该路段的平移误差比例。
    """
    pose_error = get_relative_pose(Rt1, Rt2)
    dx = pose_error[0, 3]
    dy = pose_error[1, 3]
    dz = pose_error[2, 3]
    return np.sqrt(dx**2 + dy**2 + dz**2)

def eulerAnglesToRotationMatrix(theta):
    """
    将三个欧拉角转换为 [3, 3] 旋转矩阵。

    输入 theta 的形状为 [3]，顺序是绕 x/y/z 轴的角度 [ax, ay, az]，单位为弧度。
    分别构造三个轴的旋转矩阵，再按 R_z @ R_y @ R_x 相乘。
    这是本项目使用的欧拉角约定，与 euler_from_matrix() 的提取方式对应。
    """
    R_x = np.array([[1, 0, 0],
                    [0, np.cos(theta[0]), -np.sin(theta[0])],
                    [0, np.sin(theta[0]), np.cos(theta[0])]
                    ])
    R_y = np.array([[np.cos(theta[1]), 0, np.sin(theta[1])],
                    [0, 1, 0],
                    [-np.sin(theta[1]), 0, np.cos(theta[1])]
                    ])
    R_z = np.array([[np.cos(theta[2]), -np.sin(theta[2]), 0],
                    [np.sin(theta[2]), np.cos(theta[2]), 0],
                    [0, 0, 1]
                    ])
    R = np.dot(R_z, np.dot(R_y, R_x))
    return R

def normalize_angle_delta(angle):
    """对一个角度差进行一次 +/-2*pi 修正，使其靠近 [-pi, pi]，输入输出单位均为弧度。

    angle > pi 时减去 2*pi，angle < -pi 时加上 2*pi，否则原样返回。
    当前实现只修正一次，因此不能保证任意大的角度都被归入 [-pi, pi]。
    """
    if(angle > np.pi):
        angle = angle - 2 * np.pi
    elif(angle < -np.pi):
        angle = 2 * np.pi + angle
    return angle

def pose_6DoF_to_matrix(pose):
    """将形状为 [6] 的位姿向量转换成 [4, 4] 齐次变换矩阵。

    输入为 [ax, ay, az, tx, ty, tz]，旋转角使用弧度，平移使用米。
    先将前三项转换成旋转矩阵 R，再与平移列 t 拼成 [R | t]，
    最后补上 [0, 0, 0, 1]。实际返回的是 4x4 矩阵。
    """
    R = eulerAnglesToRotationMatrix(pose[:3])
    t = pose[3:].reshape(3, 1)
    R = np.concatenate((R, t), 1)
    R = np.concatenate((R, np.array([[0, 0, 0, 1]])), 0)
    return R

def pose_accu(Rt_pre, R_rel):
    """将一次相对运动累积到已有位姿上，返回更新后的 [4, 4] 位姿矩阵。

    Rt_pre 是上一时刻相对于轨迹起点的 [4, 4] 位姿矩阵；
    R_rel 虽然名字中有 R，实际传入的是形状为 [6] 的相对位姿向量。
    更新公式为 T_next = T_previous @ T_relative，矩阵乘法同时处理旋转和平移。
    """
    Rt_rel = pose_6DoF_to_matrix(R_rel)
    return Rt_pre @ Rt_rel

def path_accu(pose):
    """将一串相对位姿累积成完整轨迹。

    输入 pose 的形状为 [M, 6]，包含按时间排列的 M 次相对运动。
    输出是长度为 M+1 的 Python 列表，每项为一个 [4, 4] NumPy 位姿矩阵。
    第一项固定为单位矩阵，所以这里的全局轨迹以初始帧为参考；
    对 N 帧图像的 N-1 个相对位姿调用后，可得到 N 个轨迹位姿。
    """
    answer = [np.eye(4)]
    for index in range(pose.shape[0]):
        pose_ = pose_accu(answer[-1], pose[index, :])
        answer.append(pose_)
    return answer

def moving_average(x, w):
    """对一维序列 x 做窗口长度为 w 的滑动平均，本项目用于平滑视觉选择记录。

    使用全 1 窗口卷积后除以 w，边界以外按零处理，边界位置仍除以完整窗口长度。
    返回 NumPy 数组；通常 len(x) >= w，此时输出长度与 x 相同。
    若 w > len(x)，np.convolve(..., 'same') 的输出长度为 w。
    """
    return np.convolve(x, np.ones(w), 'same') / w

def rmse_err_cal(pose_est, pose_gt):
    """计算逐步相对位姿的平移和旋转 RMSE，返回两个标量 (t_rmse, r_rmse)。

    两个输入的形状均为 [M, 6]，分别对应 M 步的预测和真实相对位姿。
    每步先将三个分量的误差平方相加，再对 M 步取平均并开平方。
    t_rmse 的单位为米，r_rmse 的单位为弧度，后者在 kitti_eval() 中再转换成度。
    旋转项直接比较三个欧拉角分量，没有进行角度环绕处理，
    与 rotationError() 返回的整体旋转角度差是两种不同的计算方式。
    """
    t_rmse = np.sqrt(np.mean(np.sum((pose_est[:, 3:] - pose_gt[:, 3:])**2, -1)))
    r_rmse = np.sqrt(np.mean(np.sum((pose_est[:, :3] - pose_gt[:, :3])**2, -1)))
    return t_rmse, r_rmse

def trajectoryDistances(poses):
    """根据轨迹位姿的位置，计算各帧的累计路程和速度。

    输入 poses 是含 N 个 [4, 4] 位姿矩阵的列表，或形状为 [N, 4, 4] 的数组。
    返回 dist、speed 两个长度为 N 的列表，首项均为 0：
        dist[i]：从起点到第 i 帧的累计三维路程，单位为米。
        speed[i]：第 i-1 帧到第 i 帧的位移长度乘以 10，单位为米/秒。
    速度计算固定假设图像采样率为 10 Hz；当前评估代码传入的是真实轨迹。
    """
    dist = [0]
    speed = [0]
    for i in range(len(poses) - 1):
        cur_frame_idx = i
        next_frame_idx = cur_frame_idx + 1
        P1 = poses[cur_frame_idx]
        P2 = poses[next_frame_idx]
        dx = P1[0, 3] - P2[0, 3]
        dy = P1[1, 3] - P2[1, 3]
        dz = P1[2, 3] - P2[2, 3]
        dist.append(dist[i] + np.sqrt(dx**2 + dy**2 + dz**2))
        speed.append(np.sqrt(dx**2 + dy**2 + dz**2) * 10)
    return dist, speed

def lastFrameFromSegmentLength(dist, first_frame, len_):
    """寻找从指定起始帧出发、行驶距离首次严格超过目标路段长度的帧索引。

    dist 为各帧累计路程，first_frame 为起始帧索引，len_ 为目标长度（米）。
    返回满足 dist[i] - dist[first_frame] > len_ 的第一个 i；找不到时返回 -1。
    KITTI 评估用它确定 100、200、……、800 米路段的终点。
    """
    for i in range(first_frame, len(dist), 1):
        if dist[i] > (dist[first_frame] + len_):
            return i
    return -1

def computeOverallErr(seq_err):
    """对所有有效路段的归一化误差取算术平均，返回 (平均平移误差, 平均旋转误差)。

    输入是非空路段记录列表，每项为：
        [起始帧索引, 旋转误差/路段长度, 平移误差/路段长度, 路段长度]。
    输出为两个标量：平移项为无量纲比例，旋转项为弧度/米。
    本函数没有转换为百分比或度/100米，这些单位转换由 kitti_eval() 完成。
    """
    t_err = 0
    r_err = 0
    seq_len = len(seq_err)
    if seq_len == 0:
        return float('nan'), float('nan')

    for item in seq_err:
        r_err += item[1]
        t_err += item[2]
    ave_t_err = t_err / seq_len
    ave_r_err = r_err / seq_len
    return ave_t_err, ave_r_err

def read_pose(line):
    """将 KITTI 位姿文本中的一行解析成 [4, 4] NumPy 齐次位姿矩阵。

    输入 line 是包含 12 个空格分隔数值的字符串，按行排列表示 [3, 4] 的 [R | t]。
    其中 R 是旋转矩阵，t 是平移列；补上最后一行 [0, 0, 0, 1] 后返回。
    """
    values= np.reshape(np.array([float(value) for value in line.split(' ')]), (3, 4))
    Rt = np.concatenate((values, np.array([[0, 0, 0, 1]])), 0)
    return Rt
    
def read_pose_from_text(path):
    """读取一条 KITTI 序列的位姿文件，同时生成相邻帧的六维相对位姿标签。

    输入 path 为文件路径，文件每行对应一帧位姿，通过 read_pose() 解析。
    对正常包含 N >= 2 帧的序列，返回两个 NumPy 数组：
        poses_abs：[N, 4, 4]，文件中原有参考系下的真实位姿矩阵。
        poses_rel：[N-1, 6]，相邻帧之间的 [ax, ay, az, tx, ty, tz]，单位为弧度和米。
    相对位姿由 inv(T_previous) @ T_current 计算，并将旋转矩阵转换成欧拉角。
    """
    with open(path) as f:
        lines = [line.split('\n')[0] for line in f.readlines()]
        poses_rel, poses_abs = [], []
        values_p = read_pose(lines[0])
        poses_abs.append(values_p)            
        for i in range(1, len(lines)):
            values = read_pose(lines[i])
            poses_rel.append(get_relative_pose_6DoF(values_p, values)) 
            values_p = values.copy()
            poses_abs.append(values) 
        poses_abs = np.array(poses_abs)
        poses_rel = np.array(poses_rel)
        
    return poses_abs, poses_rel

def saveSequence(poses, file_name):
    """将轨迹保存为 KITTI 的位姿文本格式，写入指定文件，无返回值。

    poses 为含 N 个 [4, 4] 位姿矩阵的列表或数组，file_name 为输出文件路径。
    每个位姿按行展开后取前 12 个数，也就是前三行 [R | t]，写为一行。
    采用写入模式打开文件，若文件已经存在则覆盖其内容。
    """
    with open(file_name, 'w') as f:
        for pose in poses:
            pose = pose.flatten()[:12]
            f.write(' '.join([str(r) for r in pose]))
            f.write('\n')
