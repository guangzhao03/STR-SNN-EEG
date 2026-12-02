#!/usr/bin/env bash
set -e

DATA_DIR="./data/seed"
DATA_FILES="1_20131027.mat,1_20131030.mat,1_20131107.mat"
LABEL_FILE="label.mat"

KEEP_RATES=("1.0" "0.75" "0.5" "0.25")

WINDOW_SIZE=16
OVERLAP=8
TRAIN_TOPK=1.0
EVAL_TOPK=1.0
EPOCHS=80
BATCH_SIZE=32
LR=5e-4
MAX_WINDOWS_PER_TRIAL=4
KFOLDS=5
PATIENCE=20
FEATURE_TYPE="de_LDS"

OUT_BASE="./seed_kprate"

kr_tag () {
  case "$1" in
    0.25) echo "0p25" ;;
    0.5)  echo "0p5" ;;
    0.75) echo "0p75" ;;
    1.0)  echo "1p0" ;;
    *)    echo "${1/./p}" ;;
  esac
}

mkdir -p "${OUT_BASE}"

for KR in "${KEEP_RATES[@]}"; do
  TAG=$(kr_tag "${KR}")
  EXP_DIR="${OUT_BASE}/seed3sessions_train${TRAIN_TOPK}_meanpool_kr${TAG}"
  mkdir -p "${EXP_DIR}"

  echo "============================================"
  echo "Running keep_rate=${KR}"
  echo "Output dir: ${EXP_DIR}"
  echo "============================================"

  python train.py \
    --data_dir "${DATA_DIR}" \
    --data_files "${DATA_FILES}" \
    --label_file "${LABEL_FILE}" \
    --window_size "${WINDOW_SIZE}" \
    --overlap "${OVERLAP}" \
    --keep_rate "${KR}" \
    --train_topk_ratio "${TRAIN_TOPK}" \
    --eval_topk_ratio "${EVAL_TOPK}" \
    --feature_type "${FEATURE_TYPE}" \
    --normalize \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --max_windows_per_trial "${MAX_WINDOWS_PER_TRIAL}" \
    --k_folds "${KFOLDS}" \
    --patience "${PATIENCE}" \
    --save_dir "${EXP_DIR}/checkpoints" \
    > "${EXP_DIR}/seed3sessions_meanpool.log" 2>&1

  echo "[DONE] keep_rate=${KR}"
done

echo "All keep_rate sweeps finished."