#!/bin/bash

DATA_DIR=./data/seed
SAVE_ROOT=./seed15_t_ablation_subject

SUBJECTS=$(seq 1 15)
KEEP_RATE=0.75
TRAIN_TOPK=1.0
EVAL_TOPK=0.5
TS=("1" "2" "4" "8")

mkdir -p "${SAVE_ROOT}"

for T in "${TS[@]}"; do
  EXP_DIR=${SAVE_ROOT}/seed15_T${T}_kr0p75_eval0p5
  mkdir -p "${EXP_DIR}"

  echo "=============================================================="
  echo "SEED subject-level T ablation | T=${T} | keep_rate=${KEEP_RATE} | eval_topk=${EVAL_TOPK}"
  echo "SAVE -> ${EXP_DIR}"
  echo "=============================================================="

  for sid in ${SUBJECTS}; do
    SUB_DIR=${EXP_DIR}/sub$(printf "%02d" ${sid})
    mkdir -p "${SUB_DIR}"

    DATA_FILES=$(find "${DATA_DIR}" -maxdepth 1 -type f -name "${sid}_*.mat" | sort | xargs -n 1 basename | paste -sd, -)

    echo ">>> subject ${sid}"
    echo "    data_files=${DATA_FILES}"

    if [ -z "${DATA_FILES}" ]; then
      echo "[ERROR] No data files found for subject ${sid}" | tee -a "${EXP_DIR}/driver_errors.log"
      continue
    fi

    python train.py \
      --data_dir "${DATA_DIR}" \
      --data_files "${DATA_FILES}" \
      --label_file label.mat \
      --window_size 16 \
      --overlap 8 \
      --batch_size 32 \
      --epochs 80 \
      --lr 5e-4 \
      --keep_rate ${KEEP_RATE} \
      --T ${T} \
      --max_windows_per_trial 4 \
      --train_topk_ratio ${TRAIN_TOPK} \
      --eval_topk_ratio ${EVAL_TOPK} \
      --k_folds 5 \
      --feature_type de_LDS \
      --normalize \
      --save_dir "${SUB_DIR}" \
      2>&1 | tee "${SUB_DIR}/train.log"
  done
done