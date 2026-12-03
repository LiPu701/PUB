#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/Innovation/PCM3

s2_run=pcm7v2_s2_from_7s1_gpu0_s1
pre=results/pcm7_40_40_ground_s1_gpu1_s1/checkpoints/stage1_last.pth
data=./data/data_ground
cache=cache/ground_256x512
py=/opt/anaconda3/bin/python

test -d "$data"
test -d "$cache"
test -s "$pre"
mkdir -p "results/$s2_run"
exec > "results/$s2_run/pipeline.log" 2>&1

export TZ=Asia/Shanghai
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VIO_SEG_LENGTHS=5,10,15,20 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg PYTHONUNBUFFERED=1
unset PYTHONPATH

mark() {
    printf '%s %s\n' "$(date -Iseconds)" "$*"
}
trap 'rc=$?; mark "pipeline exit=$rc phase=$phase" | tee "results/$s2_run/status.txt"' EXIT

phase=preflight
mark "phase=$phase" | tee "results/$s2_run/status.txt"
nvidia-smi -i 0 --query-gpu=index,pci.bus_id,memory.used,memory.free,memory.total,utilization.gpu --format=csv
test -z "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)"
idle_memory=$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)
test "$idle_memory" -le 1618
"$py" - << 'PY'
import os, torch
assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
assert torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()
print('CUDA:', torch.__version__, torch.cuda.get_device_properties(0))
PY

phase=stage2_train
mark "phase=$phase" | tee "results/$s2_run/status.txt"
"$py" train_crvio.py --preset PCM7v2 --stage 2 --pretrain "$pre" \
    --data_dir "$data" --img_cache "$cache" --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage2 40 --lr_policy 1e-4 --lr_est 1e-5 --freeze_est_epochs 10 \
    --target_usage 0.25 --stage2_freeze_visual true \
    --workers 8 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 1 \
    --visual_types noise photometric occlusion blur blank \
    --experiment_name "$s2_run" > "results/$s2_run/train.stdout.log" 2>&1

s2_ckpt="results/$s2_run/checkpoints/stage2_last.pth"
test -s "$s2_ckpt"

phase=stage2_benchmark
mark "phase=$phase" | tee "results/$s2_run/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$s2_ckpt" --data-dir "$data" \
    --name "${s2_run}_benchmark" --gpu 0 --include-policy --extra-match 10

phase=stage2_call_gaps
mark "phase=$phase" | tee "results/$s2_run/status.txt"
"$py" tools/call_gaps.py \
    results/"${s2_run}_benchmark_learned"/files/*_raw.npz \
    results/"${s2_run}_benchmark_match25"/files/*_raw.npz \
    results/"${s2_run}_benchmark_match10"/files/*_raw.npz > "results/$s2_run/call_gaps.json"

phase=stage2_diag
mark "phase=$phase" | tee "results/$s2_run/status.txt"
"$py" tools/pcm_diag.py --ckpt "$s2_ckpt" --data_dir "$data" --gpu 0 \
    --out "results/$s2_run/diag_last.json" > "results/$s2_run/diag_last.log" 2>&1

phase=complete
