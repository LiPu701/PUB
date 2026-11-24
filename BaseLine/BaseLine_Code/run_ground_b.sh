#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage (inside tmux): bash run_ground_b.sh PHYSICAL_GPU [5|10|40]'
    echo 'Runs ground Baseline B to the target Warmup epoch (default: 5), then evaluates full and rand0 on m2_tree.'
    echo 'Rerun with 10 or 40 to continue from the saved optimizer state. Results: results/baseline_ground_b_wd0/'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
gpu=${1:-}
epochs=${2:-5}
if [[ $# -gt 2 || ! $gpu =~ ^(0|[1-9][0-9]*)$ || ! $epochs =~ ^(5|10|40)$ ]]; then
    usage >&2
    exit 2
fi
if [[ -z ${TMUX:-} ]]; then
    echo 'Run this experiment inside tmux.' >&2
    exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
unset PYTHONPATH

python_bin=${PYTHON:-/opt/anaconda3/bin/python}
experiment=baseline_ground_b_wd0
run_dir="results/$experiment"
eval_dir="$run_dir/warmup_$epochs"
flownet=./pretrain_models/flownets_bn_EPE2.459.pth.tar
checkpoint=$(printf '%s/checkpoints/%03d.pth' "$run_dir" "$((epochs - 1))")
resume="$run_dir/checkpoints/resume_state.pth"
common_args=(--data_dir ./data/data_ground --gpu_ids 0 --seed 0 --val_seq m2_tree --seg_lengths 5 10 15 20)

mkdir -p "$eval_dir"
exec 9>"$run_dir/.lock"
flock -n 9 || { echo "Experiment is already running: $experiment" >&2; exit 1; }

if [[ ! -f "$eval_dir/.training_complete" ]]; then
    resume_args=()
    if [[ -f "$resume" ]]; then
        resume_args=(--resume "$resume")
    fi
    "$python_bin" -u train.py "${common_args[@]}" \
        --experiment_name "$experiment" --pretrain_flownet "$flownet" \
        --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
        --optimizer Adam --weight_decay 0 --lr_warmup 5e-4 --Lambda 3e-5 \
        --epochs_warmup "$epochs" --epochs_joint 0 --epochs_fine 0 --save_every "$epochs" \
        "${resume_args[@]}" 2>&1 | tee -a "$eval_dir/train.log"
    if [[ ! -s "$checkpoint" ]]; then
        echo "Missing checkpoint for Warmup epoch $epochs: $checkpoint" >&2
        exit 1
    fi
    touch "$eval_dir/.training_complete"
fi

"$python_bin" - "$checkpoint" "$flownet" <<'PY' | tee "$eval_dir/visual_weights.tsv"
import sys

import torch


def rms(tensor):
    return tensor.float().square().mean().sqrt().item()


trained = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
initial = torch.load(sys.argv[2], map_location='cpu', weights_only=False)['state_dict']
print('weight\tFlowNet_init_rms\ttrained_rms')
prefix = 'Feature_net.'
for name, value in trained.items():
    if name.startswith(prefix + 'conv') and name.endswith('.0.weight'):
        feature_name = name.removeprefix(prefix)
        print(f'{feature_name}\t{rms(initial[feature_name]):.8e}\t{rms(value):.8e}')
print(f"visual_head.weight\t-\t{rms(trained[prefix + 'visual_head.weight']):.8e}")
PY

for mode in full rand0; do
    "$python_bin" -u test.py "${common_args[@]}" --model "$checkpoint" \
        --mode "$mode" --primary_seq m2_tree --no_plots \
        --save_dir "$eval_dir" --experiment_name "$mode" 2>&1 | tee "$eval_dir/$mode.log"
done
