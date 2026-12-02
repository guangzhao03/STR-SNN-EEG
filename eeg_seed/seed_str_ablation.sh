#!/bin/bash

DATA_DIR=./data/seed
SAVE_ROOT=./seed15_str_ablation_subject

SUBJECTS=$(seq 1 15)
TRAIN_TOPK=1.0
KEEP_RATES=("1.0" "0.75")
EVAL_TOPKS=("1.0" "0.5" "0.25")
T=4

mkdir -p "${SAVE_ROOT}"

for kr in "${KEEP_RATES[@]}"; do
  for etopk in "${EVAL_TOPKS[@]}"; do
    TAG_KR=${kr/./p}
    TAG_ET=${etopk/./p}
    EXP_DIR=${SAVE_ROOT}/seed15_train1p0_eval${TAG_ET}_kr${TAG_KR}_T${T}
    mkdir -p "${EXP_DIR}"

    echo "=============================================================="
    echo "SEED subject-level STR ablation | keep_rate=${kr} | eval_topk=${etopk} | T=${T}"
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
        --keep_rate ${kr} \
        --T ${T} \
        --max_windows_per_trial 4 \
        --train_topk_ratio ${TRAIN_TOPK} \
        --eval_topk_ratio ${etopk} \
        --k_folds 5 \
        --feature_type de_LDS \
        --normalize \
        --save_dir "${SUB_DIR}" \
        2>&1 | tee "${SUB_DIR}/train.log"
    done
  done
done