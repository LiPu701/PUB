#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/Innovation/PCM3

run=pcm5_ground_phase1_gpu2_s0
dir="results/$run"
matrix="${run}_benchmark"
zero="${run}_zero_benchmark"
pretrain=results/pcm4_ground_s1_gpu4_s0/checkpoints/stage1_last.pth
data=./data/data_ground
cache=cache/ground_256x512
py=/opt/anaconda3/bin/python

test -f "$pretrain"
test -d "$data"
test -d "$cache"
test ! -e "results/$matrix"
test ! -e "results/$zero"
mkdir "$dir"
cp -- "$0" "$dir/launch.sh"
exec > "$dir/pipeline.log" 2>&1

export TZ=Asia/Shanghai
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export VIO_SEG_LENGTHS=5,10,15,20 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg PYTHONUNBUFFERED=1
unset PYTHONPATH

mark() {
    printf '%s %s\n' "$(date -Iseconds)" "$*"
}
trap 'rc=$?; mark "pipeline exit=$rc phase=$phase" | tee "$dir/status.txt"' EXIT

phase=preflight
mark "phase=$phase" | tee "$dir/status.txt"
nvidia-smi -i 2 --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv
"$py" - <<'PY'
import os
import torch

assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '2'
assert torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()
print('CUDA:', torch.__version__, torch.cuda.get_device_properties(0))
PY

phase=train
mark "phase=$phase" | tee "$dir/status.txt"
"$py" train_crvio.py --preset PCM5 --stage 2 --pretrain "$pretrain" \
    --s0_use_xi false --fuse_frozen_weight 1.0 --policy_signal full \
    --data_dir "$data" --img_cache "$cache" --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage2 40 --lr_policy 1e-4 --lr_est 1e-5 --target_usage 0.25 --stage2_freeze_visual true \
    --workers 8 --gpu 0 --amp bf16 --batch_size 32 --seed 0 \
    --visual_types noise photometric occlusion blur blank --experiment_name "$run" > "$dir/train.stdout.log" 2>&1

ckpt="$dir/checkpoints/stage2_last.pth"
test -s "$ckpt"
phase=benchmark
mark "phase=$phase" | tee "$dir/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$ckpt" --data-dir "$data" --name "$matrix" --gpu 0 --include-policy
phase=zero_benchmark
mark "phase=$phase" | tee "$dir/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$ckpt" --data-dir "$data" --name "$zero" --gpu 0 --include-policy --policy_signal zero

phase=call_gaps
mark "phase=$phase" | tee "$dir/status.txt"
"$py" tools/call_gaps.py results/"${matrix}_learned"/files/*_raw.npz results/"${matrix}_match25"/files/*_raw.npz \
    results/"${zero}_learned"/files/*_raw.npz results/"${zero}_match25"/files/*_raw.npz > "$dir/call_gaps.json"
phase=complete