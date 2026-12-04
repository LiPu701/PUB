#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/BaseLine/BaseLine_Code

EXP=baseline_kitti_6seq_l3e5_gpu0_s0
DATA=./data/data_kitti
PY=/opt/anaconda3/bin/python

test -e "$DATA"
test -s ./pretrain_models/flownets_bn_EPE2.459.pth.tar
mkdir -p "results/$EXP"
exec > "results/$EXP/pipeline.log" 2>&1

export TZ=Asia/Shanghai
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export VIO_SEG_LENGTHS=100,200,300,400,500,600,700,800
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
unset PYTHONPATH

mark() {
    printf '%s %s\n' "$(date -Iseconds)" "$*"
}
trap 'rc=$?; mark "pipeline exit=$rc phase=$phase" | tee "results/$EXP/status.txt"' EXIT

phase=preflight
mark "phase=$phase" | tee "results/$EXP/status.txt"
nvidia-smi -i 0 --query-gpu=index,pci.bus_id,memory.used,memory.free,memory.total,utilization.gpu --format=csv
"$PY" - << 'PY'
import os, torch
assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '0'
assert torch.cuda.device_count() == 1
print('CUDA:', torch.__version__, torch.cuda.get_device_properties(0))
PY

phase=train
mark "phase=$phase" | tee "results/$EXP/status.txt"
"$PY" -u train.py \
  --data_dir "$DATA" \
  --gpu_ids 0 \
  --train_seq 00 01 02 04 06 08 \
  --val_seq 09 \
  --seg_lengths 100 200 300 400 500 600 700 800 \
  --epochs_warmup 40 --epochs_joint 40 --epochs_fine 20 \
  --batch_size 16 --Lambda 3e-5 --seed 0 --workers 4 \
  --experiment_name "$EXP" > "results/$EXP/train.stdout.log" 2>&1

test -s "results/$EXP/checkpoints/last.pth"

phase=eval_last
mark "phase=$phase" | tee "results/$EXP/status.txt"
"$PY" -u test.py \
  --data_dir "$DATA" \
  --gpu_ids 0 \
  --train_seq 00 01 02 04 06 08 \
  --val_seq 05 07 10 \
  --primary_seq 05 07 10 \
  --seg_lengths 100 200 300 400 500 600 700 800 \
  --model "./results/$EXP/checkpoints/last.pth" \
  --experiment_name "${EXP}_eval_last" \
  --mode matrix > "results/$EXP/eval_last.log" 2>&1

if [ -f "results/$EXP/checkpoints/best.pth" ]; then
  phase=eval_best
  mark "phase=$phase" | tee "results/$EXP/status.txt"
  "$PY" -u test.py \
    --data_dir "$DATA" \
    --gpu_ids 0 \
    --train_seq 00 01 02 04 06 08 \
    --val_seq 05 07 10 \
    --primary_seq 05 07 10 \
    --seg_lengths 100 200 300 400 500 600 700 800 \
    --model "./results/$EXP/checkpoints/best.pth" \
    --experiment_name "${EXP}_eval_best" \
    --mode matrix > "results/$EXP/eval_best.log" 2>&1
fi

phase=complete
