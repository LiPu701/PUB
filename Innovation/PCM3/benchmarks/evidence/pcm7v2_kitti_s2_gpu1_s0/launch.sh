#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/Innovation/PCM3

full_run=pcm7v2_kitti_full_gpu1_s0
s1_run=pcm7v2_kitti_s1_gpu1_s0
s2_run=pcm7v2_kitti_s2_gpu1_s0
data=./data/data_kitti
cache=cache/kitti_256x512
flownet=pretrain_models/flownets_bn_EPE2.459.pth.tar
py=/opt/anaconda3/bin/python

test -e "$data"
test -d "$cache"
test -s "$flownet"
mkdir -p "results/$full_run" "results/$s1_run" "results/$s2_run"
exec > "results/$full_run/pipeline.log" 2>&1

export TZ=Asia/Shanghai
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VIO_SEG_LENGTHS=100,200,300,400,500,600,700,800 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
unset PYTHONPATH

mark() {
    printf '%s %s\n' "$(date -Iseconds)" "$*"
}
trap 'rc=$?; mark "pipeline exit=$rc phase=$phase" | tee "results/$full_run/status.txt"' EXIT

phase=preflight
mark "phase=$phase" | tee "results/$full_run/status.txt"
nvidia-smi -i 1 --query-gpu=index,pci.bus_id,memory.used,memory.free,memory.total,utilization.gpu --format=csv
"$py" - << 'PY'
import os, torch
assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '1'
assert torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()
print('CUDA:', torch.__version__, torch.cuda.get_device_properties(0))
PY

phase=stage1_train
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" train_crvio.py --preset PCM7v2 --stage 1 \
    --data_dir "$data" --img_cache "$cache" --dt 0.1 --seq_len 11 \
    --train_seq 00 01 02 04 06 08 --val_seq 09 --test_seq 05 07 10 \
    --epochs_stage1 60 --lr_stage1 3.5e-4 --pretrain_flownet "$flownet" \
    --workers 4 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 0 \
    --visual_types noise photometric occlusion blur blank \
    --experiment_name "$s1_run" > "results/$s1_run/train.stdout.log" 2>&1

s1_ckpt="results/$s1_run/checkpoints/stage1_last.pth"
test -s "$s1_ckpt"

phase=stage1_benchmark
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" tools/benchmark.py --dataset kitti --ckpt "$s1_ckpt" --data-dir "$data" \
    --name "${s1_run}_benchmark" --gpu 0

phase=stage1_diag
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" tools/pcm_diag.py --ckpt "$s1_ckpt" --data_dir "$data" --gpu 0 \
    --out "results/$s1_run/diag_last.json" > "results/$s1_run/diag_last.log" 2>&1

phase=stage2_train
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" train_crvio.py --preset PCM7v2 --stage 2 --pretrain "$s1_ckpt" \
    --data_dir "$data" --img_cache "$cache" --dt 0.1 --seq_len 11 \
    --train_seq 00 01 02 04 06 08 --val_seq 09 --test_seq 05 07 10 \
    --epochs_stage2 40 --lr_policy 1e-4 --lr_est 1e-5 --freeze_est_epochs 10 \
    --target_usage 0.25 --stage2_freeze_visual true \
    --workers 4 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 0 \
    --visual_types noise photometric occlusion blur blank \
    --experiment_name "$s2_run" > "results/$s2_run/train.stdout.log" 2>&1

s2_ckpt="results/$s2_run/checkpoints/stage2_last.pth"
test -s "$s2_ckpt"

phase=stage2_benchmark
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" tools/benchmark.py --dataset kitti --ckpt "$s2_ckpt" --data-dir "$data" \
    --name "${s2_run}_benchmark" --gpu 0 --include-policy --extra-match 10

phase=stage2_call_gaps
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" tools/call_gaps.py \
    results/"${s2_run}_benchmark_learned"/files/*_raw.npz \
    results/"${s2_run}_benchmark_match25"/files/*_raw.npz \
    results/"${s2_run}_benchmark_match10"/files/*_raw.npz > "results/$s2_run/call_gaps.json"

phase=stage2_diag
mark "phase=$phase" | tee "results/$full_run/status.txt"
"$py" tools/pcm_diag.py --ckpt "$s2_ckpt" --data_dir "$data" --gpu 0 \
    --out "results/$s2_run/diag_last.json" > "results/$s2_run/diag_last.log" 2>&1

phase=complete
