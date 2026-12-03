#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/Innovation/PCM3

export TZ=Asia/Shanghai
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export VIO_SEG_LENGTHS=5,10,15,20
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

py=/opt/anaconda3/bin/python
run=pcm6v4_fast_gpu1_s0
pre=results/pcm6v3_ground_s2_l4_s0/checkpoints/stage2_last.pth
data=data/data_ground
cache=cache/ground_256x512

exec > results/$run/pipeline.log 2>&1

mark() { printf '%s %s\n' $(date -Iseconds) $*; }
on_exit() {
    rc=$?
    mark fast exit=$rc phase=$phase elapsed=${SECONDS}s | tee results/$run/status.txt
}
trap on_exit EXIT

test -s $pre

phase=train_policy
mark phase=$phase | tee results/$run/status.txt
$py train_crvio.py --preset PCM6v4 --stage 2 --pretrain $pre --policy_signal full \
    --data_dir $data --img_cache $cache --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage2 20 --freeze_est_epochs 20 --lr_policy 2e-4 --lr_est 0 \
    --eta 0.10 --lambda_c_lr 0.02 --target_usage 0.25 --stage2_freeze_visual true \
    --workers 8 --gpu 0 --amp bf16 --batch_size 64 --grad_accum 1 --seed 0 \
    --visual_types noise photometric occlusion blur blank \
    --experiment_name $run > results/$run/train.stdout.log 2>&1

ckpt=results/$run/checkpoints/stage2_last.pth
test -s $ckpt

phase=eval_policy_full
mark phase=$phase | tee results/$run/status.txt
$py test_crvio.py --ckpt $ckpt --data_dir $data --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --gpu 0 --seed 0 --policy learned --decision sample --num_runs 5 --experiment_name ${run}_learned
$py test_crvio.py --ckpt $ckpt --data_dir $data --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --gpu 0 --seed 0 --policy learned --decision threshold --match_usage 25 --experiment_name ${run}_match25
$py test_crvio.py --ckpt $ckpt --data_dir $data --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --gpu 0 --seed 0 --policy learned --decision threshold --match_usage 10 --experiment_name ${run}_match10

phase=eval_policy_zero
mark phase=$phase | tee results/$run/status.txt
$py test_crvio.py --ckpt $ckpt --data_dir $data --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --gpu 0 --seed 0 --policy learned --decision sample --num_runs 5 --policy_signal zero --experiment_name ${run}_zero_learned
$py test_crvio.py --ckpt $ckpt --data_dir $data --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --gpu 0 --seed 0 --policy learned --decision threshold --match_usage 25 --policy_signal zero --experiment_name ${run}_zero_match25
$py test_crvio.py --ckpt $ckpt --data_dir $data --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --gpu 0 --seed 0 --policy learned --decision threshold --match_usage 10 --policy_signal zero --experiment_name ${run}_zero_match10

phase=call_gaps_and_summary
mark phase=$phase | tee results/$run/status.txt
$py tools/call_gaps.py \
    results/${run}_learned/files/*_raw.npz \
    results/${run}_match25/files/*_raw.npz \
    results/${run}_match10/files/*_raw.npz \
    results/${run}_zero_learned/files/*_raw.npz \
    results/${run}_zero_match25/files/*_raw.npz \
    results/${run}_zero_match10/files/*_raw.npz > results/$run/call_gaps.json

$py - << 'PYEOF'
import json, numpy as np
run = 'pcm6v4_fast_gpu1_s0'
prim = ['m2_building2', 'm2_street2', 'm3_varyingillu01']
all4 = prim + ['m3_occlusion01']
out = {}
for m in ['learned', 'match25', 'match10', 'zero_learned', 'zero_match25', 'zero_match10']:
    d = json.load(open(f'results/{run}_{m}/files/metrics.json'))
    runs = d['runs']
    def agg(seqs):
        return {k: {'mean': float(np.mean([np.mean([r[s][k] for s in seqs]) for r in runs])),
                    'std': float(np.std([np.mean([r[s][k] for s in seqs]) for r in runs]))}
                for k in ('t_rel', 'r_rel', 't_rmse', 'r_rmse', 'usage')}
    per = {s: {k: {'mean': float(np.mean([r[s][k] for r in runs])), 'std': float(np.std([r[s][k] for r in runs]))}
               for k in ('t_rel', 'r_rel', 't_rmse', 'r_rmse', 'usage')} for s in all4}
    out[m] = {'num_runs': len(runs), 'threshold': d.get('threshold'), 'primary': agg(prim), 'all_sequences': agg(all4), 'per_sequence': per}
with open(f'results/{run}/summary_fast.json', 'w') as f:
    json.dump(out, f, indent=2)
PYEOF

phase=complete
