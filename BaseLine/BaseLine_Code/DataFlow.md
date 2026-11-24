# 训练
1. [KITTI Dataset](./dataset\KITTI_dataset.py#31)

读取位姿(11\*6)、相对位姿(10\*6)、图像数据(11帧)、IMU数据(101\*6)与片段首尾间位姿转角并存放在字典self.samples中

2. [创建KITTI Dataset](./train.py#160)

同时包装为[train_loader = torch.utils.data.DataLoader](./train.py#167);

3. [取样操作定义](./dataset\KITTI_dataset.py#61)

定义KITTI Dataset的__getitem__方法

4. [遍历取数据](./train.py#90)

调用[KITTI.__getitem__]取得数据同时进行[transform]进行[ToTensor] → [Resize]处理图像

取数据时由于batch size = 16，Dataloader每次取16条数据

5. [进入模型](./train.py#189)

model(imgs, imus, ...)
    ↓
[DeepVIO.forward(img, imu, ...)](./model.py#186)
包括Encoder，Pose_RNN，PolicyNet
    ↓
[Encoder](./model.py#54)
fv, fi = self.Feature_net(img, imu)
    ↓
[Pose_RNN](./model.py#147)
self.Feature_net(img, imu)
    ↓
[PolicyNet](./model.py#128)
logit, decision = self.Policy_net(p_in.detach(), temp)

6. [计算损失](./train.py#111)
   
然后进行loss.backward()与optimizer.step()

# 测试

1. [读取测试数据：data_partition](./utils/kitti_eval.py#L23)

读取图像路径、IMU和真实位姿，按时间顺序分段。普通片段包含11帧图像、101\*6的IMU数据和10\*6的真实相对位姿。

2. [创建测试对象：KITTI_tester](./test.py#L66)

为05、07、10序列分别创建data_partition，存入self.dataloader列表。

3. [取样操作定义](./utils/kitti_eval.py#L48)

定义data_partition的__getitem__方法，图像经过Resize → ToTensor减去0.5 → 拼接，返回图像、IMU和真实相对位姿。

4. [创建模型并加载参数](./test.py#L69)

创建DeepVIO，加载训练好的模型参数，调用model.eval()切换到评估模式。

5. [遍历数据并进入模型](./test.py#L79)

tester.eval → [test_one_path](./utils/kitti_eval.py#L74) → 按顺序取出每个片段 → [送入DeepVIO](./utils/kitti_eval.py#L81)，得到预测相对位姿、视觉选择结果和概率。

每个片段延续上一片段的LSTM状态hc；测试只做预测，不更新模型参数。

6. [拼接结果并计算误差](./utils/kitti_eval.py#L85)

将各片段预测拼成完整序列，通过[kitti_eval](./utils/kitti_eval.py#L120)与真实位姿比较，计算平移误差、旋转误差和视觉使用率。

其中[path_accu](./utils/utils.py#L136)将相对位姿累积成完整轨迹，轨迹等结果存入self.est，误差存入self.errors。

7. [绘图与保存结果](./test.py#L80)

tester.generate_plots绘制轨迹等图表，tester.save_text保存预测轨迹，最后打印各序列的误差。

结果保存在`./results/<experiment_name>/files/`。
