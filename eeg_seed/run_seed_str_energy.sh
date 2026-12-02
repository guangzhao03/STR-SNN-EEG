#!/bin/bash
set -e

DATA_DIR=./data/seed
ROOT=./ablation_seed_STR
OUT=./energy_seed_str

mkdir -p ${OUT}

for kr in 1.0 0.75 0.5 0.25; do
  EXP_DIR=${ROOT}/kr${kr}
  echo "===== SEED STR energy | keep_rate=${kr} ====="
  echo "EXP_DIR=${EXP_DIR}"

  python measure_seed_efficiency_ablation.py \
    --data_dir ${DATA_DIR} \
    --label_file label.mat \
    --exp_dir ${EXP_DIR} \
    --keep_rate ${kr} \
    --T 4 \
    --feature_type de_LDS \
    --window_size 16 \
    --overlap 8 \
    --batch_size 32 \
    --normalize \
    --device cuda \
    --out_fold_csv ${OUT}/kr${kr}_fold.csv \
    --out_summary_csv ${OUT}/kr${kr}_summary.csv

  python energy_from_efficiency_csv.py \
    --in_csv ${OUT}/kr${kr}_summary.csv \
    --out_csv ${OUT}/kr${kr}_energy.csv
done