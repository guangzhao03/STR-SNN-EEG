#!/bin/bash
set -e

DATA_DIR=./data/deap
SAVE_ROOT=./ablation_deap_T
LABELS=("valence" "arousal")
TS=(1 2 4 8)
SUBJECTS=$(seq 1 32)

mkdir -p ${SAVE_ROOT}

for label in "${LABELS[@]}"; do
  for T in "${TS[@]}"; do
    echo "===== DEAP | label=${label} | T=${T} ====="
    for sid in ${SUBJECTS}; do
      echo ">>> subject=${sid}"
      python train.py \
        --data_dir ${DATA_DIR} \
        --subject_id ${sid} \
        --label_type ${label} \
        --window_size 128 \
        --overlap 64 \
        --batch_size 64 \
        --epochs 60 \
        --lr 1e-3 \
        --keep_rate 0.5 \
        --T ${T} \
        --max_windows_per_trial 4 \
        --train_topk_ratio 0.5 \
        --eval_topk_ratio 1.0 \
        --k_folds 5 \
        --patience 10 \
        --normalize \
        --save_dir ${SAVE_ROOT}/${label}_T${T}/sub$(printf "%02d" ${sid})
    done
  done
done