import argparse
import os
import torch
import logging
from pathlib import Path
from utils import custom_transform
from dataset.KITTI_dataset import KITTI
from model import DeepVIO
from common_motion import common_motion_losses
from collections import defaultdict
from utils.kitti_eval import KITTI_tester
import numpy as np
import math

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--data_dir', type=str, default='/nfs/turbo/coe-hunseok/mingyuy/KITTI_odometry', help='path to the dataset')
parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
parser.add_argument('--save_dir', type=str, default='./results', help='path to save the result')

parser.add_argument('--train_seq', nargs='+', default=['00', '01', '02', '04', '06', '08', '09'], help='sequences for training')
parser.add_argument('--val_seq', nargs='+', default=['05', '07', '10'], help='sequences for validation')
parser.add_argument('--seed', type=int, default=0, help='random seed')

parser.add_argument('--img_w', type=int, default=512, help='image width')
parser.add_argument('--img_h', type=int, default=256, help='image height')
parser.add_argument('--v_f_len', type=int, default=512, help='visual feature length')
parser.add_argument('--i_f_len', type=int, default=256, help='imu feature length')
parser.add_argument('--fuse_method', type=str, default='cat', help='fusion method [cat, soft, hard]')
parser.add_argument('--imu_dropout', type=float, default=0, help='dropout for the IMU encoder')

parser.add_argument('--rnn_hidden_size', type=int, default=1024, help='size of the LSTM latent')
parser.add_argument('--rnn_dropout_out', type=float, default=0.2, help='dropout for the LSTM output layer')
parser.add_argument('--rnn_dropout_between', type=float, default=0.2, help='dropout within LSTM')

parser.add_argument('--weight_decay', type=float, default=5e-6, help='weight decay for the optimizer')
parser.add_argument('--batch_size', type=int, default=16, help='batch size')
parser.add_argument('--seq_len', type=int, default=11, help='sequence length for LSTM')
parser.add_argument('--workers', type=int, default=4, help='number of workers')
parser.add_argument('--epochs_warmup', type=int, default=40, help='number of epochs for warmup')
parser.add_argument('--epochs_joint', type=int, default=40, help='number of epochs for joint training')
parser.add_argument('--epochs_fine', type=int, default=20, help='number of epochs for finetuning')
parser.add_argument('--lr_warmup', type=float, default=5e-4, help='learning rate for warming up stage')
parser.add_argument('--lr_joint', type=float, default=5e-5, help='learning rate for joint training stage')
parser.add_argument('--lr_fine', type=float, default=1e-6, help='learning rate for finetuning stage')
parser.add_argument('--eta', type=float, default=0.05, help='exponential decay factor for temperature')
parser.add_argument('--temp_init', type=float, default=5, help='initial temperature for gumbel-softmax')
parser.add_argument('--Lambda', type=float, default=3e-5, help='penalty factor for the visual encoder usage')
parser.add_argument('--full_visual', action='store_true', help='use both modalities at every training and validation step')
parser.add_argument('--common_dim', type=int, default=64, help='dimension of each normalized common motion representation')
parser.add_argument('--lambda_mot', type=float, default=0.0, help='weight of the shared relative rotation loss')
parser.add_argument('--lambda_align', type=float, default=0.0, help='weight of the paired common motion alignment loss')

parser.add_argument('--experiment_name', type=str, default='experiment', help='experiment name')
parser.add_argument('--optimizer', type=str, default='Adam', help='type of optimizer [Adam, SGD]')

parser.add_argument('--pretrain_flownet',type=str, default='./pretrain_models/flownets_bn_EPE2.459.pth.tar', help='wehther to use the pre-trained flownet')
parser.add_argument('--pretrain', type=str, default=None, help='path to the pretrained model')
parser.add_argument('--hflip', default=False, action='store_true', help='whether to use horizonal flipping as augmentation')
parser.add_argument('--color', default=False, action='store_true', help='whether to use color augmentations')

parser.add_argument('--print_frequency', type=int, default=10, help='print frequency for loss values')
parser.add_argument('--weighted', default=False, action='store_true', help='whether to use weighted sum')

args = parser.parse_args()
if args.common_dim < 1:
    parser.error('--common_dim must be positive')
if any(not math.isfinite(weight) or weight < 0 for weight in (args.lambda_mot, args.lambda_align)):
    parser.error('--lambda_mot and --lambda_align must be finite and non-negative')
use_common_motion = args.lambda_mot > 0 or args.lambda_align > 0
args.full_visual = args.full_visual or use_common_motion

# Set the random seed
torch.manual_seed(args.seed) ## torch.manual_seed() sets the seed for generating random numbers. It ensures that the results are reproducible across different runs of the code. By setting a specific seed value, you can control the randomness in your experiments, which is particularly useful for debugging and comparing results.
np.random.seed(args.seed) ## np.random.seed() sets the seed for NumPy's random number generator. Similar to torch.manual_seed(), it ensures that the random numbers generated by NumPy are consistent across different runs of the code. This is important for reproducibility, especially when using NumPy for data manipulation or generating random samples.

def update_status(ep, args, model):
    if ep < args.epochs_warmup:  # Warmup stage
        lr = args.lr_warmup
        selection = 'random'
        temp = args.temp_init
    elif ep >= args.epochs_warmup and ep < args.epochs_warmup + args.epochs_joint: # Joint training stage
        lr = args.lr_joint
        selection = 'gumbel-softmax'
        temp = args.temp_init * math.exp(-args.eta * (ep-args.epochs_warmup))
    elif ep >= args.epochs_warmup + args.epochs_joint: # Finetuning stage
        lr = args.lr_fine
        selection = 'gumbel-softmax'
        temp = args.temp_init * math.exp(-args.eta * (ep-args.epochs_warmup))
    if args.full_visual:
        model.Policy_net.requires_grad_(False)
        selection = 'all'
    elif ep < args.epochs_warmup + args.epochs_joint:
        model.Policy_net.requires_grad_(selection == 'gumbel-softmax')
    return lr, selection, temp

def train(model, optimizer, train_loader, selection, temp, logger, ep, p=0.5, weighted=False):
    
    mse_losses = []
    penalties = []
    data_len = len(train_loader)
    device = next(model.parameters()).device

    for i, (imgs, imus, gts, rot, weight) in enumerate(train_loader):

        imgs = imgs.to(device=device, dtype=torch.float32)
        imus = imus.to(device=device, dtype=torch.float32)
        gts = gts.to(device=device, dtype=torch.float32)
        weight = weight.to(device=device, dtype=torch.float32)

        optimizer.zero_grad() ## Zero the gradients of the optimizer to prevent accumulation from previous iterations.
                
        outputs = model(imgs, imus, temp=temp, selection=selection, p=p, return_common=use_common_motion)
        poses, decisions = outputs[:2]
        
        if not weighted:
            angle_loss = torch.nn.functional.mse_loss(poses[:,:,:3], gts[:, :, :3])
            translation_loss = torch.nn.functional.mse_loss(poses[:,:,3:], gts[:, :, 3:])
        else:
            weight = weight/weight.sum()
            angle_loss = (weight.unsqueeze(-1).unsqueeze(-1) * (poses[:,:,:3] - gts[:, :, :3]) ** 2).mean()
            translation_loss = (weight.unsqueeze(-1).unsqueeze(-1) * (poses[:,:,3:] - gts[:, :, 3:]) ** 2).mean()
        
        pose_loss = 100 * angle_loss + translation_loss        
        penalty = pose_loss.new_zeros(()) if selection == 'all' else decisions[:, :, 0].sum(-1).mean()
        loss = pose_loss + args.Lambda * penalty
        if use_common_motion:
            common = outputs[4]
            motion_loss, align_loss = common_motion_losses(common, gts)
            if args.lambda_mot > 0:
                loss = loss + args.lambda_mot * motion_loss
            if args.lambda_align > 0:
                loss = loss + args.lambda_align * align_loss
        
        loss.backward() ## Compute the gradients of the loss with respect to the model parameters using backpropagation. This populates the gradients in each parameter's .grad attribute.
        optimizer.step() ## Update the model parameters based on the computed gradients. This step applies the optimization algorithm (e.g., SGD, Adam) to adjust the model's weights in order to minimize the loss.
        
        if i % args.print_frequency == 0: 
            message = f'Epoch: {ep}, iters: {i}/{data_len}, pose loss: {pose_loss.item():.6f}, penalty: {penalty.item():.6f}, loss: {loss.item():.6f}'
            if use_common_motion:
                z_visual, z_imu = common[:2]
                var_visual = z_visual.detach().flatten(0, 1).var(dim=0, unbiased=False).mean().item()
                var_imu = z_imu.detach().flatten(0, 1).var(dim=0, unbiased=False).mean().item()
                message += (f', L_mot: {motion_loss.item():.6f}, L_align: {align_loss.item():.6f}, '
                            f'z_visual_var: {var_visual:.6g}, z_imu_var: {var_imu:.6g}')
            print(message)
            logger.info(message)

        mse_losses.append(pose_loss.item())
        penalties.append(penalty.item())

    return np.mean(mse_losses), np.mean(penalties)


def main():

    # Create Dir
    file_dir = Path(args.save_dir) / args.experiment_name
    checkpoints_dir = file_dir / 'checkpoints'
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    log_dir = file_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logs
    logger = logging.getLogger(args.experiment_name)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(str(log_dir) + '/train_%s.txt'%args.experiment_name)
    file_handler.setLevel(logging.INFO)  # 设置文件处理器接收的日志级别
    file_handler.setFormatter(formatter)  # 使用前面定义的格式
    logger.addHandler(file_handler)      # 把文件处理器连接到日志记录器
    logger.info('----------------------------------------TRAINING----------------------------------')
    logger.info('PARAMETER ...')
    logger.info(args) ##logger.info() is used to log informational messages. In this case, it logs the string 'PARAMETER ...' and the contents of the args object, which contains the command-line arguments passed to the script. This is useful for keeping a record of the parameters used during training for reproducibility and debugging purposes.
    
    # Load the dataset
    transform_train = [custom_transform.ToTensor(),
                       custom_transform.Resize((args.img_h, args.img_w))]
    if args.hflip: ## If the --hflip argument is provided when running the script, this condition will be true, and the RandomHorizontalFlip transformation will be added to the list of transformations applied to the training data. This means that during training, each image has a 50% chance of being horizontally flipped, which can help improve the model's robustness to variations in the input data.
        transform_train += [custom_transform.RandomHorizontalFlip()]
    if args.color: ## If the --color argument is provided when running the script, this condition will be true, and the RandomColorAug transformation will be added to the list of transformations applied to the training data. This means that during training, each image has a 50% chance of undergoing random color augmentations, which can help improve the model's robustness to variations in lighting and color conditions.
        transform_train += [custom_transform.RandomColorAug()]
    transform_train = custom_transform.Compose(transform_train)

    train_dataset = KITTI(args.data_dir,
                        sequence_length=args.seq_len,
                        train_seqs=args.train_seq,
                        transform=transform_train
                        )
    logger.info('train_dataset: ' + str(train_dataset))
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,  ## shuffle=True means that the order of the data samples will be randomized at the beginning of each epoch. This helps to prevent the model from learning any unintended patterns in the order of the data and can improve generalization.
        num_workers=args.workers,
        pin_memory=True ## pin_memory=True means that the data loader will copy the tensors into CUDA pinned memory before returning them. Pinned memory (also known as page-locked memory) allows for faster and more efficient data transfer between the CPU and GPU, which can improve training performance, especially when using GPUs for computation.
    )
    
    # GPU selections
    str_ids = args.gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        id = int(str_id)
        if id >= 0:
            gpu_ids.append(id)
    if len(gpu_ids) > 0:
        torch.cuda.set_device(gpu_ids[0])
    device = torch.device(f'cuda:{gpu_ids[0]}' if gpu_ids else 'cpu')
    
    # Initialize the tester
    tester = KITTI_tester(args)

    # Model initialization
    network = DeepVIO(args, common_dim=args.common_dim if use_common_motion else None)

    # Continual training or not
    if args.pretrain is not None:
        network.load_checkpoint(args.pretrain)
        print('load model %s'%args.pretrain)
        logger.info('load model %s'%args.pretrain)
    else:
        print('Training from scratch')
        logger.info('Training from scratch')
    
    # Use the pre-trained flownet or not
    if args.pretrain_flownet and args.pretrain is None:
        pretrained_w = torch.load(args.pretrain_flownet, map_location='cpu')
        model_dict = network.Feature_net.state_dict()
        update_dict = {k: v for k, v in pretrained_w['state_dict'].items() if k in model_dict}
        model_dict.update(update_dict)
        network.Feature_net.load_state_dict(model_dict)

    network.to(device)
    model = torch.nn.DataParallel(network, device_ids=gpu_ids) if gpu_ids else network

    checkpoint_epoch = Path(args.pretrain).stem if args.pretrain else ''
    init_epoch = int(checkpoint_epoch) + 1 if checkpoint_epoch.isdecimal() else 0
    
    # Initialize the optimizer
    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), 
                                     eps=1e-08, weight_decay=args.weight_decay)
    
    best = 10000

    total_epochs = args.epochs_warmup + args.epochs_joint + args.epochs_fine
    for ep in range(init_epoch, total_epochs):
        
        lr, selection, temp = update_status(ep, args, network)
        optimizer.param_groups[0]['lr'] = lr
        message = f'Epoch: {ep}, lr: {lr}, selection: {selection}, temperaure: {temp:.5f}'
        print(message)
        logger.info(message)

        model.train()
        avg_pose_loss, avg_penalty_loss = train(model, optimizer, train_loader, selection, temp, logger, ep, p=0.5)
        
        # Save the model after training
        torch.save(network.state_dict(), checkpoints_dir / f'{ep:003}.pth')
        message = f'Epoch {ep} training finished, pose loss: {avg_pose_loss:.6f}, penalty_loss: {avg_penalty_loss:.6f}, model saved'
        print(message)
        logger.info(message)
        
        if ep > args.epochs_warmup + args.epochs_joint or (args.full_visual and ep == total_epochs - 1):
            # Evaluate the model
            print('Evaluating the model')
            logger.info('Evaluating the model')
            with torch.no_grad(): ## torch.no_grad() is a context manager that disables gradient calculation. It is used during evaluation or inference to reduce memory consumption and speed up computations since gradients are not needed when the model is not being trained. This is particularly useful when evaluating the model on a validation or test set, as it prevents unnecessary computation of gradients and saves memory.
                model.eval()
                eval_selection = 'all' if args.full_visual else 'gumbel-softmax'
                errors = tester.eval(model, selection=eval_selection, num_gpu=max(1, len(gpu_ids)))
        
            t_rel = np.mean([errors[i]['t_rel'] for i in range(len(errors))])
            r_rel = np.mean([errors[i]['r_rel'] for i in range(len(errors))])
            t_rmse = np.mean([errors[i]['t_rmse'] for i in range(len(errors))])
            r_rmse = np.mean([errors[i]['r_rmse'] for i in range(len(errors))])
            usage = np.mean([errors[i]['usage'] for i in range(len(errors))])

            if t_rel < best:
                best = t_rel 
                torch.save(network.state_dict(), checkpoints_dir / f'best_{best:.2f}.pth')
        
            message = f'Epoch {ep} evaluation finished , t_rel: {t_rel:.4f}, r_rel: {r_rel:.4f}, t_rmse: {t_rmse:.4f}, r_rmse: {r_rmse:.4f}, usage: {usage:.4f}, best t_rel: {best:.4f}'
            logger.info(message)
            print(message)
    
    message = f'Training finished, best t_rel: {best:.4f}'
    logger.info(message)
    print(message)

if __name__ == "__main__":
    main()




