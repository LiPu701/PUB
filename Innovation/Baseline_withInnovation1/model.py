import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.nn.init import kaiming_normal_, orthogonal_
import numpy as np
from torch.distributions.utils import broadcast_all, probs_to_logits, logits_to_probs, lazy_property, clamp_probs
import torch.nn.functional as F


def conv(batchNorm, in_planes, out_planes, kernel_size=3, stride=1, dropout=0):
    if batchNorm:
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=(kernel_size - 1) // 2, bias=False),
            nn.BatchNorm2d(out_planes), 
            nn.LeakyReLU(0.1, inplace=True),
            ## x ≥ 0：输出 x
            ## x < 0：输出 0.1 × x
            nn.Dropout(dropout)
            #训练时随机将部分特征元素置零  
        )
    else:
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=(kernel_size - 1) // 2, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(dropout)  
        )
# 输出尺寸 = floor((输入尺寸 + 2×padding - kernel_size) / stride) + 1， 通道数由in_planes到out_planes

# The inertial encoder for raw imu data
class Inertial_encoder(nn.Module): #[16, 10, 11, 6]
    def __init__(self, opt):
        super(Inertial_encoder, self).__init__()

        self.encoder_conv = nn.Sequential(
            nn.Conv1d(6, 64, kernel_size=3, padding=1),
            ##[160, 6, 11] -> [160, 64, 11]
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(opt.imu_dropout),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            ##[160, 64, 11] -> [160, 128, 11]
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(opt.imu_dropout),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            ##[160, 128, 11] -> [160, 256, 11]
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(opt.imu_dropout))
        self.proj = nn.Linear(256 * 1 * 11, opt.i_f_len) #[160, 256, 11] -> [160, 2816]

    def forward(self, x):
        # x: (N, seq_len, 11, 6)
        batch_size = x.shape[0]
        seq_len = x.shape[1]
        x = x.view(batch_size * seq_len, x.size(2), x.size(3))    # x: [160, 11, 6]
        x = self.encoder_conv(x.permute(0, 2, 1))   #after permute: [160, 11, 6] -> [160, 6，11]
        out = self.proj(x.view(x.shape[0], -1))                   # [160, 256]
        return out.view(batch_size, seq_len, 256)  #[16, 10, 256]

class Encoder(nn.Module):
    def __init__(self, opt):
        super(Encoder, self).__init__()
        # CNN
        self.opt = opt
        self.conv1 = conv(True, 6, 64, kernel_size=7, stride=2, dropout=0.2) #[160, 64, 128, 256]
        self.conv2 = conv(True, 64, 128, kernel_size=5, stride=2, dropout=0.2) #[160, 128, 64, 128]
        self.conv3 = conv(True, 128, 256, kernel_size=5, stride=2, dropout=0.2) #[160, 256, 32, 64]
        self.conv3_1 = conv(True, 256, 256, kernel_size=3, stride=1, dropout=0.2) #[160, 256, 32, 64]
        self.conv4 = conv(True, 256, 512, kernel_size=3, stride=2, dropout=0.2) #[160, 512, 16, 32]
        self.conv4_1 = conv(True, 512, 512, kernel_size=3, stride=1, dropout=0.2) #[160, 512, 16, 32]
        self.conv5 = conv(True, 512, 512, kernel_size=3, stride=2, dropout=0.2) #[160, 512, 8, 16]
        self.conv5_1 = conv(True, 512, 512, kernel_size=3, stride=1, dropout=0.2) #[160, 512, 8, 16]
        self.conv6 = conv(True, 512, 1024, kernel_size=3, stride=2, dropout=0.5) #[160, 1024, 4, 8]
        # Comput the shape based on diff image size 
        __tmp = Variable(torch.zeros(1, 6, opt.img_w, opt.img_h)) #[1, 6, 512, 256]
        __tmp = self.encode_image(__tmp) #[1, 1024, 8, 4]

        self.visual_head = nn.Linear(int(np.prod(__tmp.size())), opt.v_f_len) # np.prod(__tmp.size()):32768, v_f_len:512
        self.inertial_encoder = Inertial_encoder(opt) #[16, 10, 256]

    def forward(self, img, imu):#img:[16,11,3,256,512], imu:[16,101,6]
        v = torch.cat((img[:, :-1], img[:, 1:]), dim=2) #cat是按维度拼接，dim=2表示在通道维度上拼接，[16, 10, 6, 256, 512]
        batch_size = v.size(0) #16
        seq_len = v.size(1) #10

        # image CNN
        v = v.view(batch_size * seq_len, v.size(2), v.size(3), v.size(4)) # [160, 6, 256, 512]
        v = self.encode_image(v) #[160, 1024, 4, 8]
        v = v.view(batch_size, seq_len, -1)  # (16, 10, 32768)
        v = self.visual_head(v)  # (16, 10, 512)
        
        # IMU CNN
        imu = torch.cat([imu[:, i * 10:i * 10 + 11, :].unsqueeze(1) for i in range(seq_len)], dim=1)
        '''
        windows = []

        for i in range(seq_len):
            # 取所有片段中，对应时间段的11个IMU点
            window = imu[:, i * 10:i * 10 + 11, :]  # [16, 11, 6]

            # 添加“图像时间间隔”这一维
            window = window.unsqueeze(1)            # [16, 1, 11, 6]

            windows.append(window)

        # 沿新增的维度拼接10个窗口
        imu = torch.cat(windows, dim=1)             # [16, 10, 11, 6]
        '''
        imu = self.inertial_encoder(imu) #[16, 10, 256]
        return v, imu

    def encode_image(self, x):
        out_conv2 = self.conv2(self.conv1(x))
        out_conv3 = self.conv3_1(self.conv3(out_conv2))
        out_conv4 = self.conv4_1(self.conv4(out_conv3))
        out_conv5 = self.conv5_1(self.conv5(out_conv4))
        out_conv6 = self.conv6(out_conv5)
        return out_conv6


# The fusion module
class Fusion_module(nn.Module):
    def __init__(self, opt):
        super(Fusion_module, self).__init__()
        self.fuse_method = opt.fuse_method
        self.f_len = opt.i_f_len + opt.v_f_len
        if self.fuse_method == 'soft':
            self.net = nn.Sequential(
                nn.Linear(self.f_len, self.f_len))
        elif self.fuse_method == 'hard':
            self.net = nn.Sequential(
                nn.Linear(self.f_len, 2 * self.f_len))

    def forward(self, v, i):
        if self.fuse_method == 'cat':
            return torch.cat((v, i), -1)
        elif self.fuse_method == 'soft':
            feat_cat = torch.cat((v, i), -1)
            weights = self.net(feat_cat)
            return feat_cat * weights
        elif self.fuse_method == 'hard':
            feat_cat = torch.cat((v, i), -1)
            weights = self.net(feat_cat)
            weights = weights.view(v.shape[0], v.shape[1], self.f_len, 2)
            mask = F.gumbel_softmax(weights, tau=1, hard=True, dim=-1)
            return feat_cat * mask[:, :, :, 0]

# The policy network module
class PolicyNet(nn.Module):
    def __init__(self, opt):
        super(PolicyNet, self).__init__()
        in_dim = opt.rnn_hidden_size + opt.i_f_len #rnn_hidden_size:1024 , i_f_len:256
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.BatchNorm1d(256),
            nn.Linear(256, 32),
            nn.LeakyReLU(0.1, inplace=True),
            nn.BatchNorm1d(32),
            nn.Linear(32, 2))

    def forward(self, x, temp):
        logits = self.net(x)
        hard_mask = F.gumbel_softmax(logits, tau=temp, hard=True, dim=-1)
        return logits, hard_mask

# The pose estimation network
class Pose_RNN(nn.Module):
    def __init__(self, opt):
        super(Pose_RNN, self).__init__()

        # The main RNN network
        f_len = opt.v_f_len + opt.i_f_len #768
        self.rnn = nn.LSTM(
            input_size=f_len,
            hidden_size=opt.rnn_hidden_size, #1024
            num_layers=2,
            dropout=opt.rnn_dropout_between,
            batch_first=True)

        self.fuse = Fusion_module(opt)

        # The output networks
        self.rnn_drop_out = nn.Dropout(opt.rnn_dropout_out)
        self.regressor = nn.Sequential(
            nn.Linear(opt.rnn_hidden_size, 128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(128, 6))

    def forward(self, fv, fv_alter, fi, dec, prev=None):
        if prev is not None:
            prev = (prev[0].transpose(1, 0).contiguous(), prev[1].transpose(1, 0).contiguous())
        
        # Select between fv and fv_alter
        v_in = fv * dec[:, :, :1] + fv_alter * dec[:, :, -1:] if fv_alter is not None else fv
        fused = self.fuse(v_in, fi)
        
        out, hc = self.rnn(fused) if prev is None else self.rnn(fused, prev)
        out = self.rnn_drop_out(out) #[16, 1, 1024]
        pose = self.regressor(out) #[16, 1, 6]

        hc = (hc[0].transpose(1, 0).contiguous(), hc[1].transpose(1, 0).contiguous())
        #hc：(h：[16, 2, 1024] ,c：[16, 2, 1024])
        return pose, hc



class DeepVIO(nn.Module):
    def __init__(self, opt, common_dim=None):
        super(DeepVIO, self).__init__()

        self.Feature_net = Encoder(opt)
        self.Pose_net = Pose_RNN(opt)
        self.Policy_net = PolicyNet(opt)
        self.opt = opt
        
        initialization(self)

        self.common_motion = None
        if common_dim is not None:
            from common_motion import CommonMotion

            # Give all experiment groups the same backbone initialization and RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.common_motion = CommonMotion(opt.v_f_len, opt.i_f_len, common_dim)

    def load_checkpoint(self, filename):
        weights = torch.load(filename, map_location='cpu')
        common_keys = [key for key in weights if key.startswith('common_motion.')]
        if self.common_motion is None:
            for key in common_keys:
                del weights[key]
        elif not common_keys:
            weights.update({key: value for key, value in self.state_dict().items()
                            if key.startswith('common_motion.')})
        self.load_state_dict(weights)

    def forward(self, img, imu, is_first=True, hc=None, temp=5, selection='gumbel-softmax', p=0.5,
                return_common=False):
        fv, fi = self.Feature_net(img, imu)
        outputs = self.estimate_pose(fv, fi, is_first, hc, temp, selection, p)
        if return_common:
            return (*outputs, self.common_motion(fv, fi))
        return outputs

    def estimate_pose(self, fv, fi, is_first, hc, temp, selection, p):
        batch_size = fv.shape[0] #16
        seq_len = fv.shape[1] #10

        if selection == 'all':
            poses, hc = self.Pose_net(fv, None, fi, None, hc)
            decisions = fv.new_tensor([1.0, 0.0]).expand(batch_size, seq_len - int(is_first), 2)
            return poses, decisions, decisions, hc

        poses, decisions, logits= [], [], []
        hidden = torch.zeros(batch_size, self.opt.rnn_hidden_size).to(fv.device) if hc is None else hc[0].contiguous()[:, -1, :]
        fv_alter = torch.zeros_like(fv) # zero padding in the paper, can be replaced by other 
        
        for i in range(seq_len):
            if i == 0 and is_first:
                # The first relative pose is estimated by both images and imu by default
                pose, hc = self.Pose_net(fv[:, i:i+1, :], None, fi[:, i:i+1, :], None, hc)
            else:
                if selection == 'gumbel-softmax':
                    # Otherwise, sample the decision from the policy network
                    p_in = torch.cat((fi[:, i, :], hidden), -1)
                    '''
                    fi[:, i, :]:[16, 256]
                    hidden:   [16, 1024]
                    ↓ 沿最后一维拼接
                    p_in:      [16, 1280]
                    '''
                    logit, decision = self.Policy_net(p_in.detach(), temp) #[16, 2]
                    decision = decision.unsqueeze(1) #[16, 1, 2]
                    logit = logit.unsqueeze(1) #[16, 1, 2]
                    pose, hc = self.Pose_net(fv[:, i:i+1, :], fv_alter[:, i:i+1, :], fi[:, i:i+1, :], decision, hc)
                    '''
                    fv[:, i:i+1, :]       [16, 1, 512]
                    fv_alter[:, i:i+1, :] [16, 1, 512]
                    fi[:, i:i+1, :]       [16, 1, 256]
                    decision              [16, 1, 2]
                    hc                    两个 [16, 2, 1024]
                    ↓ Pose_net
                    pose                  [16, 1, 6]
                    新的 hc               两个 [16, 2, 1024]
                    '''
                    decisions.append(decision)
                    logits.append(logit)
                elif selection == 'random':
                    decision = (torch.rand(fv.shape[0], 1, 2) < p).float()
                    decision[:,:,1] = 1-decision[:,:,0]
                    decision = decision.to(fv.device)
                    logit = 0.5*torch.ones((fv.shape[0], 1, 2)).to(fv.device)
                    pose, hc = self.Pose_net(fv[:, i:i+1, :], fv_alter[:, i:i+1, :], fi[:, i:i+1, :], decision, hc)
                    decisions.append(decision)
                    logits.append(logit)
            poses.append(pose)
            hidden = hc[0].contiguous()[:, -1, :]

        poses = torch.cat(poses, dim=1)
        if not decisions:
            empty = fv.new_empty(batch_size, 0, 2)
            return poses, empty, empty, hc
        decisions = torch.cat(decisions, dim=1)
        logits = torch.cat(logits, dim=1)
        probs = torch.nn.functional.softmax(logits, dim=-1)

        return poses, decisions, probs, hc


def initialization(net):
    #Initilization
    for m in net.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d) or isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Linear):
            kaiming_normal_(m.weight.data)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LSTM):
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    torch.nn.init.kaiming_normal_(param.data)
                elif 'weight_hh' in name:
                    torch.nn.init.kaiming_normal_(param.data)
                elif 'bias_ih' in name:
                    param.data.fill_(0)
                elif 'bias_hh' in name:
                    param.data.fill_(0)
                    n = param.size(0)
                    start, end = n//4, n//2
                    param.data[start:end].fill_(1.)
        elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
