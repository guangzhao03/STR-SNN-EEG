#!/bin/bash
set -e

DATA_DIR=./data/seed
SAVE_ROOT=./ablation_seed_T
T=8

mkdir -p ${SAVE_ROOT}

echo "===== SEED | T=${T} ====="
python train.py \
  --data_dir ${DATA_DIR} \
  --label_file label.mat \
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
  --feature_type de_LDS \
  --normalize \
  --save_dir ${SAVE_ROOT}/T${T}