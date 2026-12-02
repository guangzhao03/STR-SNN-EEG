#!/bin/bash
set -e

DATA_DIR=./data/deap
ROOT=./ablation_deap_T
OUT=./energy_deap_t

mkdir -p ${OUT}

for label in valence arousal; do
  for T in 1 2 4 8; do
    EXP_DIR=${ROOT}/${label}_T${T}
    echo "===== DEAP T energy | label=${label} | T=${T} ====="

    python measure_deap_efficiency_ablation.py \
      --data_dir ${DATA_DIR} \
      --exp_dir ${EXP_DIR} \
      --label_type ${label} \
      --keep_rate 0.5 \
      --T ${T} \
      --window_size 128 \
      --overlap 64 \
      --batch_size 64 \
      --normalize \
      --device cuda \
      --out_subject_csv ${OUT}/${label}_T${T}_subject.csv \
      --out_summary_csv ${OUT}/${label}_T${T}_summary.csv

    python energy_from_efficiency_csv.py \
      --in_csv ${OUT}/${label}_T${T}_summary.csv \
      --out_csv ${OUT}/${label}_T${T}_energy.csv
  done
done