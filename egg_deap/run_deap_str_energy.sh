#!/bin/bash
set -e

DATA_DIR=./data/deap
ROOT=./ablation_deap_STR
OUT=./energy_deap_str

mkdir -p ${OUT}

for label in valence arousal; do
  for kr in 1.0 0.75 0.5 0.25; do
    EXP_DIR=${ROOT}/${label}_kr${kr}
    echo "===== DEAP STR energy | label=${label} | keep_rate=${kr} ====="

    python measure_deap_efficiency_ablation.py \
      --data_dir ${DATA_DIR} \
      --exp_dir ${EXP_DIR} \
      --label_type ${label} \
      --keep_rate ${kr} \
      --T 4 \
      --window_size 128 \
      --overlap 64 \
      --batch_size 64 \
      --normalize \
      --device cuda \
      --out_subject_csv ${OUT}/${label}_kr${kr}_subject.csv \
      --out_summary_csv ${OUT}/${label}_kr${kr}_summary.csv

    python energy_from_efficiency_csv.py \
      --in_csv ${OUT}/${label}_kr${kr}_summary.csv \
      --out_csv ${OUT}/${label}_kr${kr}_energy.csv
  done
done