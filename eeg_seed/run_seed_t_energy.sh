#!/bin/bash
set -e

DATA_DIR=./data/seed
ROOT=./ablation_seed_T
OUT=./energy_seed_t

mkdir -p ${OUT}

for T in 1 2 4 8; do
  EXP_DIR=${ROOT}/T${T}
  echo "===== SEED T energy | T=${T} ====="
  echo "EXP_DIR=${EXP_DIR}"

  python measure_seed_efficiency_ablation.py \
    --data_dir ${DATA_DIR} \
    --label_file label.mat \
    --exp_dir ${EXP_DIR} \
    --keep_rate 0.75 \
    --T ${T} \
    --feature_type de_LDS \
    --window_size 16 \
    --overlap 8 \
    --batch_size 32 \
    --normalize \
    --device cuda \
    --out_fold_csv ${OUT}/T${T}_fold.csv \
    --out_summary_csv ${OUT}/T${T}_summary.csv

  python energy_from_efficiency_csv.py \
    --in_csv ${OUT}/T${T}_summary.csv \
    --out_csv ${OUT}/T${T}_energy.csv
done