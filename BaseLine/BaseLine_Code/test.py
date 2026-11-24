import argparse
import json
import os
import random
import numpy as np
import torch
from path import Path
from model import DeepVIO
from utils.kitti_eval import KITTI_tester, resolve_seg_lengths


DEFAULT_GROUND_TEST_SEQ = ['m2_building2', 'm2_street2', 'm3_varyingillu01', 'm3_occlusion01']
DEFAULT_GROUND_PRIMARY_SEQ = ['m2_building2', 'm2_street2', 'm3_varyingillu01']
DEFAULT_GROUND_STRESS_SEQ = ['m3_occlusion01']

METRIC_KEYS = ('t_rel', 'r_rel', 't_rmse', 'r_rmse', 'usage')


parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--data_dir', type=str, default='./data/data_ground', help='path to the dataset')
parser.add_argument('--gpu_ids', type=str, default='0', help='gpu ids: e.g. 0  0,1,2, 0,2. use -1 for CPU')
parser.add_argument('--save_dir', type=str, default='./results', help='path to save the result')
parser.add_argument('--seq_len', type=int, default=11, help='sequence length for LSTM')

parser.add_argument('--train_seq', nargs='+', default=['m2_bridge2', 'm2_street1', 'm2_switch', 'm3_dynamic01', 'm3_shaturn01', 'm3_wheelfloat01'], help='sequences for training')
parser.add_argument('--val_seq', nargs='+', default=DEFAULT_GROUND_TEST_SEQ, help='sequences to evaluate')
parser.add_argument('--primary_seq', nargs='+', default=DEFAULT_GROUND_PRIMARY_SEQ, help='primary normal sequences for main table mean')
parser.add_argument('--stress_seq', nargs='+', default=DEFAULT_GROUND_STRESS_SEQ, help='stress sequences reported separately')
parser.add_argument('--seg_lengths', nargs='+', type=float, default=None, help='evaluation segment lengths in meters (default: VIO_SEG_LENGTHS env or [5, 10, 15, 20])')
parser.add_argument('--seed', type=int, default=0, help='random seed for single-mode evaluation')

parser.add_argument('--img_w', type=int, default=512, help='image width')
parser.add_argument('--img_h', type=int, default=256, help='image height')
parser.add_argument('--v_f_len', type=int, default=512, help='visual feature length')
parser.add_argument('--i_f_len', type=int, default=256, help='imu feature length')
parser.add_argument('--fuse_method', type=str, default='cat', help='fusion method [cat, soft, hard]')
parser.add_argument('--imu_dropout', type=float, default=0, help='dropout for the IMU encoder')

parser.add_argument('--rnn_hidden_size', type=int, default=1024, help='size of the LSTM latent')
parser.add_argument('--rnn_dropout_out', type=float, default=0.2, help='dropout for the LSTM output layer')
parser.add_argument('--rnn_dropout_between', type=float, default=0.2, help='dropout within LSTM')

parser.add_argument('--workers', type=int, default=4, help='number of workers')
parser.add_argument('--experiment_name', type=str, default='test_ground', help='experiment name')
parser.add_argument('--model', type=str, default='./results/baseline_ground/checkpoints/last.pth', help='path to the pretrained model')
parser.add_argument('--mode', type=str, default='matrix',
                    choices=['matrix', 'policy', 'full', 'rand0', 'rand10', 'rand25', 'rand50'],
                    help='matrix runs full/rand0/rand10/rand25/rand50/policy aligned with PCM3 protocol')
parser.add_argument('--rand_seeds', nargs='+', type=int, default=[0, 1, 2], help='decision seeds for random cases in matrix mode')
parser.add_argument('--policy_seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4], help='decision seeds for policy case in matrix mode')
parser.add_argument('--no_plots', default=False, action='store_true', help='skip saving 2D trajectory / decision / speed plots')

args = parser.parse_args()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def aggregate_runs(runs, seqs, primary_seqs, stress_seqs):
    """Aggregate metrics across decision seeds using PCM3 protocol:
    average across sequences within each run first, then mean/std (ddof=0) across runs.
    """
    primary_used = [s for s in primary_seqs if s in seqs]
    stress_used = [s for s in stress_seqs if s in seqs]

    def stats(values):
        arr = np.asarray(values, dtype=np.float64)
        return {'mean': float(np.mean(arr)), 'std': float(np.std(arr, ddof=0))}

    def group_summary(target_seqs):
        if not target_seqs:
            return {}
        per_run = {k: [] for k in METRIC_KEYS}
        for run in runs:
            for k in METRIC_KEYS:
                per_run[k].append(float(np.mean([run['per_seq'][s][k] for s in target_seqs])))
        return {k: stats(per_run[k]) for k in METRIC_KEYS}

    per_seq_summary = {}
    for s in seqs:
        per_seq_summary[s] = {k: stats([run['per_seq'][s][k] for run in runs]) for k in METRIC_KEYS}

    return {
        'num_runs': len(runs),
        'primary_seqs': primary_used,
        'stress_seqs': stress_used,
        'primary': group_summary(primary_used),
        'all': group_summary(seqs),
        'stress': {s: per_seq_summary[s] for s in stress_used},
        'per_seq': per_seq_summary,
        'runs': runs,
    }


def build_cases(args):
    single_map = {
        'full': ('random', 1.0, [args.seed]),
        'rand0': ('random', 0.0, [args.seed]),
        'rand10': ('random', 0.10, [args.seed]),
        'rand25': ('random', 0.25, [args.seed]),
        'rand50': ('random', 0.50, [args.seed]),
        'policy': ('gumbel-softmax', 0.5, [args.seed]),
    }
    if args.mode != 'matrix':
        sel, p, seeds = single_map[args.mode]
        return [(args.mode, sel, p, seeds, True)]
    return [
        ('full', 'random', 1.0, [0], True),
        ('rand0', 'random', 0.0, [0], False),
        ('rand10', 'random', 0.10, list(args.rand_seeds), False),
        ('rand25', 'random', 0.25, list(args.rand_seeds), False),
        ('rand50', 'random', 0.50, list(args.rand_seeds), False),
        ('policy', 'gumbel-softmax', 0.5, list(args.policy_seeds), True),
    ]


def fmt_ms(entry):
    if not entry:
        return '-'
    if entry['std'] > 0:
        return f"{entry['mean']:.2f}±{entry['std']:.2f}"
    return f"{entry['mean']:.2f}"


def main():
    experiment_dir = Path(args.save_dir)
    experiment_dir.mkdir_p()
    file_dir = experiment_dir.joinpath('{}/'.format(args.experiment_name))
    file_dir.mkdir_p()
    result_dir = file_dir.joinpath('files/')
    result_dir.mkdir_p()

    # GPU selections
    str_ids = args.gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        id_ = int(str_id)
        if id_ >= 0:
            gpu_ids.append(id_)
    if len(gpu_ids) > 0:
        torch.cuda.set_device(gpu_ids[0])

    seg_lengths = resolve_seg_lengths(args.seg_lengths)
    print(f'Evaluating sequences={args.val_seq}, seg_lengths={seg_lengths}, mode={args.mode}')

    # Initialize the tester
    tester = KITTI_tester(args, seqs=args.val_seq, seg_lengths=seg_lengths)

    # Model initialization
    model = DeepVIO(args)
    ckpt = torch.load(args.model, map_location='cpu', weights_only=False)
    state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state_dict)
    print('load model %s' % args.model)

    # Feed model to GPU
    model.cuda(gpu_ids[0])
    model = torch.nn.DataParallel(model, device_ids=gpu_ids)
    model.eval()

    cases = build_cases(args)
    summary = {
        'model': args.model,
        'data_dir': args.data_dir,
        'mode': args.mode,
        'seg_lengths': seg_lengths,
        'val_seq': list(args.val_seq),
        'primary_seq': list(args.primary_seq),
        'stress_seq': list(args.stress_seq),
        'cases': {},
    }

    for case_name, selection, p_val, seeds, save_artifacts in cases:
        print(f'\n=== Case: {case_name} (selection={selection}, p={p_val}, seeds={seeds}) ===')
        runs = []
        for s in seeds:
            seed_all(s)
            errors = tester.eval(model, selection, num_gpu=len(gpu_ids), p=p_val)
            per_seq = {}
            for i, seq in enumerate(args.val_seq):
                per_seq[seq] = {k: float(errors[i][k]) for k in METRIC_KEYS}
                print(
                    f"  [seed {s}] Seq: {seq}, t_rel: {errors[i]['t_rel']:.4f}, r_rel: {errors[i]['r_rel']:.4f}, "
                    f"t_rmse: {errors[i]['t_rmse']:.4f}, r_rmse: {errors[i]['r_rmse']:.4f}, usage: {errors[i]['usage']:.4f}"
                )
            runs.append({'seed': int(s), 'per_seq': per_seq})

        if save_artifacts:
            case_dir = result_dir.joinpath(f'{case_name}/') if args.mode == 'matrix' else result_dir
            case_dir.mkdir_p()
            if not args.no_plots:
                tester.generate_plots(case_dir, 30)
            tester.save_text(case_dir)

        summary['cases'][case_name] = aggregate_runs(runs, args.val_seq, args.primary_seq, args.stress_seq)

    metrics_path = os.path.join(str(file_dir), 'metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print('\n=== Summary Table (Primary Normal Mean: t_rel% / r_rel deg/100m / usage%) ===')
    header = f"{'Case':<10} | {'Primary t_rel':<14} | {'Primary r_rel':<14} | {'Usage %':<12} | {'All t_rel':<14} | {'Stress t_rel':<14}"
    print(header)
    print('-' * len(header))
    for case_name, data in summary['cases'].items():
        prim = data['primary']
        all_g = data['all']
        stress_str = ', '.join(f"{s}:{fmt_ms(v['t_rel'])}" for s, v in data['stress'].items()) or '-'
        print(
            f"{case_name:<10} | {fmt_ms(prim.get('t_rel')):<14} | {fmt_ms(prim.get('r_rel')):<14} | "
            f"{fmt_ms(prim.get('usage')):<12} | {fmt_ms(all_g.get('t_rel')):<14} | {stress_str:<14}"
        )
    print(f'\nSaved structured metrics to: {metrics_path}')


if __name__ == '__main__':
    main()
