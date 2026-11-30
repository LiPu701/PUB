#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/VIO/Innovation/PCM3

export TZ=Asia/Shanghai
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3
export VIO_SEG_LENGTHS=5,10,15,20
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

py=/opt/anaconda3/bin/python
s2_run=pcm6v3_ground_s2_l4_s0
ckpt=results/$s2_run/checkpoints/stage2_last.pth
data=data/data_ground

exec > results/$s2_run/eval.log 2>&1

mark() { printf '%s %s\n' $(date -Iseconds) $*; }
on_exit() {
    rc=$?
    mark eval exit=$rc phase=$phase elapsed=${SECONDS}s | tee results/$s2_run/status.txt
}
trap on_exit EXIT

test -s $ckpt

phase=stage2_benchmark
mark phase=$phase | tee results/$s2_run/status.txt
$py tools/benchmark.py --dataset ground --ckpt $ckpt --data-dir $data --name ${s2_run}_benchmark --gpu 0 --include-policy --extra-match 10

phase=stage2_zero_benchmark
mark phase=$phase | tee results/$s2_run/status.txt
$py tools/benchmark.py --dataset ground --ckpt $ckpt --data-dir $data --name ${s2_run}_zero_benchmark --gpu 0 --include-policy --extra-match 10 --policy_signal zero

phase=stage2_call_gaps
mark phase=$phase | tee results/$s2_run/status.txt
$py tools/call_gaps.py \
    results/${s2_run}_benchmark_learned/files/*_raw.npz \
    results/${s2_run}_benchmark_match25/files/*_raw.npz \
    results/${s2_run}_benchmark_match10/files/*_raw.npz \
    results/${s2_run}_zero_benchmark_learned/files/*_raw.npz \
    results/${s2_run}_zero_benchmark_match25/files/*_raw.npz \
    results/${s2_run}_zero_benchmark_match10/files/*_raw.npz > results/$s2_run/call_gaps.json

phase=stage2_diag
mark phase=$phase | tee results/$s2_run/status.txt
$py tools/pcm_diag.py --ckpt $ckpt --data_dir $data --gpu 0 --out results/$s2_run/diag_last.json > results/$s2_run/diag_last.log 2>&1

phase=complete
