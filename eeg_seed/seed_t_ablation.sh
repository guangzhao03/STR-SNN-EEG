#!/bin/bash
set -e

DATA_DIR=./data/seed
SAVE_ROOT=./ablation_seed_T
TS=(1 2 4)

mkdir -p ${SAVE_ROOT}

for T in "${TS[@]}"; do
  echo "===== SEED | T=${T} ====="
  python train.py \
    --data_dir ${DATA_DIR} \
    --window_size 16 \
    --overlap 8 \
    --batch_size 32 \
    --epochs 80 \
    --lr 5e-4 \
    --keep_rate 0.75 \
    --T ${T} \
    --max_windows_per_trial 4 \
    --train_topk_ratio 1.0 \
    --eval_topk_ratio 1.0 \
    --k_folds 5 \
    --normalize \
    --save_dir ${SAVE_ROOT}/T${T}
done