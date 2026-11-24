import argparse
import json
import os
import re
import torch
import logging
from path import Path
from utils import custom_transform
from dataset.KITTI_dataset import KITTI
from model import DeepVIO
from collections import defaultdict
from utils.kitti_eval import KITTI_tester, resolve_seg_lengths
import numpy as np
import math

DEFAULT_GROUND_TRAIN_SEQ = ['m2_bridge2', 'm2_street1', 'm2_switch', 'm3_dynamic01', 'm3_shaturn01', 'm3_wheelfloat01']
DEFAULT_GROUND_VAL_SEQ = ['m2_tree']

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--data_dir', type=str, default='./data/data_ground', help='path to the dataset')
parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
parser.add_argument('--save_dir', type=str, default='./results', help='path to save the result')

parser.add_argument('--train_seq', nargs='+', default=DEFAULT_GROUND_TRAIN_SEQ, help='sequences for training')
parser.add_argument('--val_seq', nargs='+', default=DEFAULT_GROUND_VAL_SEQ, help='sequences for validation')
parser.add_argument('--seg_lengths', nargs='+', type=float, default=None, help='evaluation segment lengths in meters (default: VIO_SEG_LENGTHS env or [5, 10, 15, 20])')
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

parser.add_argument('--experiment_name', type=str, default='experiment', help='experiment name')
parser.add_argument('--optimizer', type=str, default='Adam', help='type of optimizer [Adam, SGD]')

parser.add_argument('--pretrain_flownet',type=str, default='./pretrain_models/flownets_bn_EPE2.459.pth.tar', help='wehther to use the pre-trained flownet')
parser.add_argument('--pretrain', type=str, default=None, help='path to the pretrained model')
parser.add_argument('--resume', type=str, default=None, help='path to resume_state.pth for resuming interrupted training')
parser.add_argument('--init_epoch', type=int, default=-1, help='starting epoch when using --pretrain (-1 = auto parse)')
parser.add_argument('--save_every', type=int, default=0, help='save {ep:03d}.pth every N epochs (0 = only stage-end, last.pth, best.pth)')
parser.add_argument('--hflip', default=False, action='store_true', help='whether to use horizonal flipping as augmentation')
parser.add_argument('--color', default=False, action='store_true', help='whether to use color augmentations')

parser.add_argument('--print_frequency', type=int, default=10, help='print frequency for loss values')
parser.add_argument('--weighted', default=False, action='store_true', help='whether to use weighted sum')

args = parser.parse_args()

# Set the random seed
torch.manual_seed(args.seed) ## torch.manual_seed() sets the seed for generating random numbers. It ensures that the results are reproducible across different runs of the code. By setting a specific seed value, you can control the randomness in your experiments, which is particularly useful for debugging and comparing results.
np.random.seed(args.seed) ## np.random.seed() sets the seed for NumPy's random number generator. Similar to torch.manual_seed(), it ensures that the random numbers generated by NumPy are consistent across different runs of the code. This is important for reproducibility, especially when using NumPy for data manipulation or generating random samples.

def update_status(ep, args, model):
    if ep < args.epochs_warmup:  # Warmup stage
        lr = args.lr_warmup
        selection = 'random'
        temp = args.temp_init
        for param in model.module.Policy_net.parameters(): # Disable the policy network
            param.requires_grad = False
    elif ep >= args.epochs_warmup and ep < args.epochs_warmup + args.epochs_joint: # Joint training stage
        lr = args.lr_joint
        selection = 'gumbel-softmax'
        temp = args.temp_init * math.exp(-args.eta * (ep-args.epochs_warmup))
        for param in model.module.Policy_net.parameters(): # Enable the policy network
            param.requires_grad = True
    elif ep >= args.epochs_warmup + args.epochs_joint: # Finetuning stage
        lr = args.lr_fine
        selection = 'gumbel-softmax'
        temp = args.temp_init * math.exp(-args.eta * (ep-args.epochs_warmup))
    return lr, selection, temp

def train(model, optimizer, train_loader, selection, temp, logger, ep, p=0.5, weighted=False):
    
    mse_losses = []
    penalties = []
    data_len = len(train_loader)

    for i, (imgs, imus, gts, rot, weight) in enumerate(train_loader):

        imgs = imgs.cuda().float() ##[16, 11, 3, 256, 512], batch size, sequence length, 3 (RGB), height, width
        imus = imus.cuda().float() ##[16, 101, 6], batch size, sequence length, 6 (3 for gyro, 3 for acc)
        gts = gts.cuda().float() ##[16, 10, 6], batch size, sequence length, 6 (3 for rotation, 3 for translation)
        weight = weight.cuda().float()

        optimizer.zero_grad() ## Zero the gradients of the optimizer to prevent accumulation from previous iterations.
                
        poses, decisions, probs, _ = model(imgs, imus, is_first=True, hc=None, temp=temp, selection=selection, p=p) ##descisions: [16, 9, 2], 9 is the number of decisions (sequence length - 2), 2 is the number of classes (use or not use visual features)
        
        if not weighted:
            angle_loss = torch.nn.functional.mse_loss(poses[:,:,:3], gts[:, :, :3])
            translation_loss = torch.nn.functional.mse_loss(poses[:,:,3:], gts[:, :, 3:])
        else:
            weight = weight/weight.sum()
            angle_loss = (weight.unsqueeze(-1).unsqueeze(-1) * (poses[:,:,:3] - gts[:, :, :3]) ** 2).mean()
            translation_loss = (weight.unsqueeze(-1).unsqueeze(-1) * (poses[:,:,3:] - gts[:, :, 3:]) ** 2).mean()
        
        pose_loss = 100 * angle_loss + translation_loss        
        penalty = (decisions[:,:,0].float()).sum(-1).mean() ##-1 is the last dimension, which is the number of decisions (sequence length - 2). The sum is taken over the last dimension to get the total number of decisions for each sample in the batch. Then, the mean is taken over the batch to get the average penalty for the batch.
        loss = pose_loss + args.Lambda * penalty 
        
        loss.backward() ## Compute the gradients of the loss with respect to the model parameters using backpropagation. This populates the gradients in each parameter's .grad attribute.
        optimizer.step() ## Update the model parameters based on the computed gradients. This step applies the optimization algorithm (e.g., SGD, Adam) to adjust the model's weights in order to minimize the loss.
        
        if i % args.print_frequency == 0: 
            message = f'Epoch: {ep}, iters: {i}/{data_len}, pose loss: {pose_loss.item():.6f}, penalty: {penalty.item():.6f}, loss: {loss.item():.6f}'
            print(message)
            logger.info(message)

        mse_losses.append(pose_loss.item())
        penalties.append(penalty.item())

    return np.mean(mse_losses), np.mean(penalties)


def _infer_init_epoch(pretrain_path, init_epoch_arg):
    if init_epoch_arg >= 0:
        return init_epoch_arg
    if pretrain_path is None:
        return 0
    m = re.search(r'(\d{3})\.pth$', os.path.basename(pretrain_path))
    return int(m.group(1)) + 1 if m else 0


def _capture_rng_state():
    state = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def main():

    # Create Dir
    experiment_dir = Path(args.save_dir)
    experiment_dir.mkdir_p() ## The mkdir_p() method is used to create the directory specified by experiment_dir. If the directory already exists, it does nothing. If any intermediate directories in the path do not exist, it creates them as well. This ensures that the entire directory structure is created without raising an error if the directory already exists.
    file_dir = experiment_dir.joinpath('{}/'.format(args.experiment_name))
    file_dir.mkdir_p() ## The mkdir_p() method is used to create the directory specified by file_dir. If the directory already exists, it does nothing. If any intermediate directories in the path do not exist, it creates them as well. This ensures that the entire directory structure is created without raising an error if the directory already exists.
    checkpoints_dir = file_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir_p()
    log_dir = file_dir.joinpath('logs/')
    log_dir.mkdir_p()

    seg_lengths = resolve_seg_lengths(args.seg_lengths)
    with open(os.path.join(str(file_dir), 'options.json'), 'w', encoding='utf-8') as f:
        cfg = dict(vars(args))
        cfg['resolved_seg_lengths'] = seg_lengths
        json.dump(cfg, f, indent=2)
    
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
    logger.info(f'Resolved seg_lengths: {seg_lengths}')
    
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
    
    # Initialize the tester
    tester = KITTI_tester(args, seqs=args.val_seq, seg_lengths=seg_lengths)

    # Model initialization
    model = DeepVIO(args)

    resume_ckpt = None
    if args.resume is not None:
        resume_ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(resume_ckpt['model'])
        print('resuming training from %s (next epoch %d)' % (args.resume, resume_ckpt['epoch'] + 1))
        logger.info('resuming training from %s (next epoch %d)' % (args.resume, resume_ckpt['epoch'] + 1))
    elif args.pretrain is not None:
        ckpt = torch.load(args.pretrain, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt)
        print('load model %s'%args.pretrain)
        logger.info('load model %s'%args.pretrain)
    else:
        print('Training from scratch')
        logger.info('Training from scratch')
    
    # Use the pre-trained flownet or not
    if args.pretrain_flownet and args.pretrain is None and args.resume is None:
        pretrained_w = torch.load(args.pretrain_flownet, map_location='cpu', weights_only=False)
        model_dict = model.Feature_net.state_dict()
        update_dict = {k: v for k, v in pretrained_w['state_dict'].items() if k in model_dict}
        model_dict.update(update_dict)
        model.Feature_net.load_state_dict(model_dict)
        logger.info(f'Loaded {len(update_dict)} FlowNet tensors from {args.pretrain_flownet}')

    # Feed model to GPU
    model.cuda(gpu_ids[0])
    model = torch.nn.DataParallel(model, device_ids = gpu_ids)

    init_epoch = (resume_ckpt['epoch'] + 1) if resume_ckpt is not None else _infer_init_epoch(args.pretrain, args.init_epoch)
    
    # Initialize the optimizer
    if args.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9)
    elif args.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), 
                                     eps=1e-08, weight_decay=args.weight_decay)

    best = 10000
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt['optimizer'])
        best = resume_ckpt.get('best', best)
        if 'rng_state' in resume_ckpt:
            _restore_rng_state(resume_ckpt['rng_state'])

    total_epochs = args.epochs_warmup + args.epochs_joint + args.epochs_fine
    stage_end_names = {
        args.epochs_warmup - 1: 'warmup_last.pth',
        args.epochs_warmup + args.epochs_joint - 1: 'joint_last.pth',
        total_epochs - 1: 'fine_last.pth',
    }

    for ep in range(init_epoch, total_epochs):
        
        lr, selection, temp = update_status(ep, args, model)
        optimizer.param_groups[0]['lr'] = lr
        message = f'Epoch: {ep}, lr: {lr}, selection: {selection}, temperaure: {temp:.5f}'
        print(message)
        logger.info(message)

        model.train()
        avg_pose_loss, avg_penalty_loss = train(model, optimizer, train_loader, selection, temp, logger, ep, p=0.5, weighted=args.weighted)
        
        # Save the model after training (business logic only; no effect on training math)
        state_dict = model.module.state_dict()
        torch.save(state_dict, f'{checkpoints_dir}/last.pth')
        if ep in stage_end_names:
            torch.save(state_dict, f'{checkpoints_dir}/{stage_end_names[ep]}')
        if args.save_every > 0 and ((ep + 1) % args.save_every == 0):
            torch.save(state_dict, f'{checkpoints_dir}/{ep:03d}.pth')
        message = f'Epoch {ep} training finished, pose loss: {avg_pose_loss:.6f}, penalty_loss: {avg_penalty_loss:.6f}, model saved'
        print(message)
        logger.info(message)
        
        if ep >= args.epochs_warmup + args.epochs_joint: ## finetuning stage: evaluate on val_seq without perturbing training RNG
            print('Evaluating the model')
            logger.info('Evaluating the model')
            rng_backup = _capture_rng_state()
            with torch.no_grad():
                model.eval()
                errors = tester.eval(model, selection='gumbel-softmax', num_gpu=len(gpu_ids))
            _restore_rng_state(rng_backup)
        
            t_rel = np.mean([errors[i]['t_rel'] for i in range(len(errors))])
            r_rel = np.mean([errors[i]['r_rel'] for i in range(len(errors))])
            t_rmse = np.mean([errors[i]['t_rmse'] for i in range(len(errors))])
            r_rmse = np.mean([errors[i]['r_rmse'] for i in range(len(errors))])
            usage = np.mean([errors[i]['usage'] for i in range(len(errors))])

            if t_rel < best:
                best = t_rel 
                torch.save(state_dict, f'{checkpoints_dir}/best.pth')
        
            message = f'Epoch {ep} evaluation finished , t_rel: {t_rel:.4f}, r_rel: {r_rel:.4f}, t_rmse: {t_rmse:.4f}, r_rmse: {r_rmse:.4f}, usage: {usage:.4f}, best t_rel: {best:.4f}'
            logger.info(message)
            print(message)

        torch.save({
            'epoch': ep,
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'best': best,
            'rng_state': _capture_rng_state(),
        }, f'{checkpoints_dir}/resume_state.pth')
    
    message = f'Training finished, best t_rel: {best:.4f}'
    logger.info(message)
    print(message)

if __name__ == "__main__":
    main()




