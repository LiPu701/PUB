#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/work/PCM3"

meta=results/pcm6v2_ground_full_l4_s0
s1_run=pcm6v2_ground_s1_l4_s0
s2_run=pcm6v2_ground_s2_l4_s0
s2_u10_run=pcm6v2_ground_s2_u10_l4_s0
data="$HOME/work/data_ground"
cache="$HOME/work/cache/ground_256x512"
flownet=pretrain_models/flownets_bn_EPE2.459.pth.tar
py=/usr/bin/python3

mkdir -p "$meta" "results/$s1_run" "results/$s2_run" "results/$s2_u10_run"
exec > "$meta/pipeline.log" 2>&1

export TZ=Asia/Shanghai
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VIO_SEG_LENGTHS=5,10,15,20 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg PYTHONUNBUFFERED=1

mark() { printf '%s %s\n' "$(date -Iseconds)" "$*"; }
on_exit() {
    rc=$?
    mark "pipeline exit=$rc phase=$phase elapsed=${SECONDS}s" | tee "$meta/status.txt"
    sync
    # 运行超过 5 分钟后无论完成或异常退出都自动关机停 GPU 计费（前 5 分钟不关机便于现场排查）
    if [ "${SECONDS}" -gt 300 ]; then
        mark "auto-poweroff triggered to stop GPU billing" | tee -a "$meta/status.txt"
        sleep 10
        sudo poweroff
    fi
}
trap on_exit EXIT

phase=preflight
mark "phase=$phase" | tee "$meta/status.txt"
nvidia-smi
"$py" -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print('CUDA OK:', torch.__version__, torch.cuda.get_device_name(0))"

phase=stage1_train
mark "phase=$phase" | tee "$meta/status.txt"
"$py" train_crvio.py --preset PCM6v2 --stage 1 \
    --data_dir "$data" --img_cache "$cache" --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage1 40 --lr_stage1 3.5e-4 --epochs_stage2 40 \
    --workers 4 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 0 \
    --visual_types noise photometric occlusion blur blank \
    --pretrain_flownet "$flownet" \
    --experiment_name "$s1_run" > "results/$s1_run/train.stdout.log" 2>&1

s1_ckpt="results/$s1_run/checkpoints/stage1_last.pth"
test -s "$s1_ckpt"

phase=stage1_benchmark
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$s1_ckpt" --data-dir "$data" --name "${s1_run}_benchmark" --gpu 0

phase=stage1_diag
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/pcm_diag.py --ckpt "$s1_ckpt" --data_dir "$data" --gpu 0 --out "results/$s1_run/diag_last.json" > "results/$s1_run/diag_last.log" 2>&1

phase=stage2_train
mark "phase=$phase" | tee "$meta/status.txt"
"$py" train_crvio.py --preset PCM6v2 --stage 2 --pretrain "$s1_ckpt" --policy_signal full \
    --data_dir "$data" --img_cache "$cache" --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage2 40 --lr_policy 1e-4 --lr_est 1e-5 --freeze_est_epochs 10 \
    --target_usage 0.25 --stage2_freeze_visual true \
    --workers 4 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 0 \
    --visual_types noise photometric occlusion blur blank \
    --experiment_name "$s2_run" > "results/$s2_run/train.stdout.log" 2>&1

s2_ckpt="results/$s2_run/checkpoints/stage2_last.pth"
test -s "$s2_ckpt"

phase=stage2_benchmark
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$s2_ckpt" --data-dir "$data" --name "${s2_run}_benchmark" --gpu 0 --include-policy --extra-match 10

phase=stage2_zero_benchmark
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$s2_ckpt" --data-dir "$data" --name "${s2_run}_zero_benchmark" --gpu 0 --include-policy --extra-match 10 --policy_signal zero

phase=stage2_call_gaps
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/call_gaps.py \
    results/"${s2_run}_benchmark_learned"/files/*_raw.npz \
    results/"${s2_run}_benchmark_match25"/files/*_raw.npz \
    results/"${s2_run}_benchmark_match10"/files/*_raw.npz \
    results/"${s2_run}_zero_benchmark_learned"/files/*_raw.npz \
    results/"${s2_run}_zero_benchmark_match25"/files/*_raw.npz \
    results/"${s2_run}_zero_benchmark_match10"/files/*_raw.npz > "results/$s2_run/call_gaps.json"

phase=stage2_diag
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/pcm_diag.py --ckpt "$s2_ckpt" --data_dir "$data" --gpu 0 --out "results/$s2_run/diag_last.json" > "results/$s2_run/diag_last.log" 2>&1

phase=stage2_u10_train
mark "phase=$phase" | tee "$meta/status.txt"
"$py" train_crvio.py --preset PCM6v2 --stage 2 --pretrain "$s1_ckpt" --policy_signal full \
    --data_dir "$data" --img_cache "$cache" --dt 0.0666667 --seq_len 11 \
    --train_seq m2_bridge2 m2_street1 m2_switch m3_dynamic01 m3_shaturn01 m3_wheelfloat01 \
    --val_seq m2_tree --test_seq m2_building2 m2_street2 m3_varyingillu01 m3_occlusion01 \
    --epochs_stage2 40 --lr_policy 1e-4 --lr_est 1e-5 --freeze_est_epochs 10 \
    --target_usage 0.10 --stage2_freeze_visual true \
    --workers 4 --gpu 0 --amp bf16 --batch_size 32 --grad_accum 1 --seed 0 \
    --visual_types noise photometric occlusion blur blank \
    --experiment_name "$s2_u10_run" > "results/$s2_u10_run/train.stdout.log" 2>&1

s2_u10_ckpt="results/$s2_u10_run/checkpoints/stage2_last.pth"
test -s "$s2_u10_ckpt"

phase=stage2_u10_benchmark
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$s2_u10_ckpt" --data-dir "$data" --name "${s2_u10_run}_benchmark" --gpu 0 --include-policy --extra-match 10

phase=stage2_u10_zero_benchmark
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/benchmark.py --dataset ground --ckpt "$s2_u10_ckpt" --data-dir "$data" --name "${s2_u10_run}_zero_benchmark" --gpu 0 --include-policy --extra-match 10 --policy_signal zero

phase=stage2_u10_call_gaps
mark "phase=$phase" | tee "$meta/status.txt"
"$py" tools/call_gaps.py \
    results/"${s2_u10_run}_benchmark_learned"/files/*_raw.npz \
    results/"${s2_u10_run}_benchmark_match25"/files/*_raw.npz \
    results/"${s2_u10_run}_benchmark_match10"/files/*_raw.npz \
    results/"${s2_u10_run}_zero_benchmark_learned"/files/*_raw.npz \
    results/"${s2_u10_run}_zero_benchmark_match25"/files/*_raw.npz \
    results/"${s2_u10_run}_zero_benchmark_match10"/files/*_raw.npz > "results/$s2_u10_run/call_gaps.json"

phase=complete
