#!/usr/bin/env bash
set -e

DATA_DIR="./data/seed"
LABEL_FILE="label.mat"

# ===== 固定你当前筛出来的较优参数 =====
KEEP_RATE="0.75"
TRAIN_TOPK="1.0"
EVAL_TOPK="0.5"
WINDOW_SIZE=16
OVERLAP=8
EPOCHS=80
BATCH_SIZE=32
LR=5e-4
MAX_WINDOWS_PER_TRIAL=4
KFOLDS=5
PATIENCE=20
FEATURE_TYPE="de_LDS"

OUT_BASE="./seed15_runs"

mkdir -p "${OUT_BASE}"

for SID in $(seq 1 15); do
  echo "=================================================="
  echo "Running subject ${SID}"
  echo "=================================================="

  # 自动抓取该被试的 3 个 session
  DATA_FILES=$(ls "${DATA_DIR}/${SID}"_*.mat 2>/dev/null | xargs -n1 basename | paste -sd "," -)

  if [ -z "${DATA_FILES}" ]; then
    echo "[WARN] No session files found for subject ${SID}, skip."
    continue
  fi

  EXP_DIR="${OUT_BASE}/sub$(printf "%02d" ${SID})"
  mkdir -p "${EXP_DIR}"

  echo "Subject ${SID} data files: ${DATA_FILES}"

  python train.py \
    --data_dir "${DATA_DIR}" \
    --data_files "${DATA_FILES}" \
    --label_file "${LABEL_FILE}" \
    --window_size "${WINDOW_SIZE}" \
    --overlap "${OVERLAP}" \
    --keep_rate "${KEEP_RATE}" \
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
    > "${EXP_DIR}/sub$(printf "%02d" ${SID})_seed3sessions.log" 2>&1

  echo "[DONE] subject ${SID}"
done

echo "All 15-subject runs finished."