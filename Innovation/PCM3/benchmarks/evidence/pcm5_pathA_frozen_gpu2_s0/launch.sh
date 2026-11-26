#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/Innovation/PCM3

run=pcm5_pathA_frozen_gpu2_s0
dir="results/$run"
pretrain=results/pcm4_ground_s2_gpu0_s0/checkpoints/stage2_last.pth
data=./data/data_ground
cache=cache/ground_256x512
py=/opt/anaconda3/bin/python

test -f "$pretrain"
test -d "$data"
test -d "$cache"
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
import os, torch
assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
assert os.environ['CUDA_VISIBLE_DEVICES'] == '2'
assert torch.cuda.device_count() == 1
print('CUDA:', torch.__version__, torch.cuda.get_device_properties(0))
PY

phase=train
mark "phase=$phase" | tee "$dir/status.txt"
"$py" train_crvio.py --preset PCM5 --stage 2 --pretrain "$pretrain" \
    --s0_use_xi false --fuse_frozen_weight 1.0 --policy_signal full \
    --data_dir "$data" --img_cache "$cache" --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage2 20 --eta 0.1 --lr_policy 1e-4 --lr_est 0 --freeze_est_epochs 20 \
    --bn_recalib_batches 0 --eval_every 5 --save_every 10 \
    --target_usage 0.25 --stage2_freeze_visual true \
    --workers 8 --gpu 0 --amp bf16 --batch_size 32 --seed 0 \
    --visual_types noise photometric occlusion blur blank --experiment_name "$run" > "$dir/train.stdout.log" 2>&1

ckpt="$dir/checkpoints/stage2_last.pth"
test -s "$ckpt"

common=(--ckpt "$ckpt" --data_dir "$data" --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 --val_seq m2_tree --gpu 0 --seed 0 --bn_recalib 0 --max_skip 0)

phase=eval_interval4
mark "phase=$phase" | tee "$dir/status.txt"
"$py" test_crvio.py "${common[@]}" --experiment_name "${run}_eval_interval4" --num_runs 1 --policy interval --policy_value 4

phase=eval_learned
mark "phase=$phase" | tee "$dir/status.txt"
"$py" test_crvio.py "${common[@]}" --experiment_name "${run}_eval_learned" --num_runs 5 --policy learned --decision sample

phase=eval_match25
mark "phase=$phase" | tee "$dir/status.txt"
"$py" test_crvio.py "${common[@]}" --experiment_name "${run}_eval_match25" --num_runs 1 --policy learned --decision threshold --match_usage 25

phase=eval_zero_learned
mark "phase=$phase" | tee "$dir/status.txt"
"$py" test_crvio.py "${common[@]}" --experiment_name "${run}_eval_zero_learned" --num_runs 5 --policy learned --decision sample --policy_signal zero

phase=eval_zero_match25
mark "phase=$phase" | tee "$dir/status.txt"
"$py" test_crvio.py "${common[@]}" --experiment_name "${run}_eval_zero_match25" --num_runs 1 --policy learned --decision threshold --match_usage 25 --policy_signal zero

phase=aggregate
mark "phase=$phase" | tee "$dir/status.txt"
"$py" tools/call_gaps.py \
    results/"${run}_eval_learned"/files/*_raw.npz \
    results/"${run}_eval_match25"/files/*_raw.npz \
    results/"${run}_eval_zero_learned"/files/*_raw.npz \
    results/"${run}_eval_zero_match25"/files/*_raw.npz > "$dir/call_gaps.json"

"$py" - <<'PY'
import json, pathlib
from tools.benchmark import PROTOCOL, summarize
proto = json.loads(pathlib.Path(PROTOCOL).read_text())
spec = proto['datasets']['ground']
run = 'pcm5_pathA_frozen_gpu2_s0'
out = {}
for mode in ['interval4', 'learned', 'match25', 'zero_learned', 'zero_match25']:
    p = pathlib.Path(f'results/{run}_eval_{mode}/files/metrics.json')
    out[mode] = summarize(json.loads(p.read_text()), spec)
pathlib.Path(f'results/{run}/summary_pathA.json').write_text(json.dumps(out, indent=2) + '\n')
print('Wrote summary_pathA.json')
PY

phase=complete
