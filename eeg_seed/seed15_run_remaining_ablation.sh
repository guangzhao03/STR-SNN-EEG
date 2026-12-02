#!/usr/bin/env bash
set -e

DATA_DIR="./data/seed"
LABEL_FILE="label.mat"

WINDOW_SIZE=16
OVERLAP=8
TRAIN_TOPK=1.0
EPOCHS=80
BATCH_SIZE=32
LR=5e-4
MAX_WINDOWS_PER_TRIAL=4
KFOLDS=5
PATIENCE=20
FEATURE_TYPE="de_LDS"

OUT_BASE="./seed15_ablation"
mkdir -p "${OUT_BASE}"

kr_tag () {
  case "$1" in
    0.25) echo "0p25" ;;
    0.5)  echo "0p5" ;;
    0.75) echo "0p75" ;;
    1.0)  echo "1p0" ;;
    *)    echo "${1/./p}" ;;
  esac
}

topk_tag () {
  case "$1" in
    0.25) echo "0p25" ;;
    0.5)  echo "0p5" ;;
    1.0)  echo "1p0" ;;
    *)    echo "${1/./p}" ;;
  esac
}

run_one_config () {
  local KR="$1"
  local ETK="$2"

  local KR_TAG
  local ETK_TAG
  KR_TAG=$(kr_tag "${KR}")
  ETK_TAG=$(topk_tag "${ETK}")

  local CFG_DIR="${OUT_BASE}/seed15_train${TRAIN_TOPK}_eval${ETK_TAG}_kr${KR_TAG}"
  mkdir -p "${CFG_DIR}"

  echo "=================================================="
  echo "Running config: keep_rate=${KR}, eval_topk=${ETK}"
  echo "Output dir: ${CFG_DIR}"
  echo "=================================================="

  for SID in $(seq 1 15); do
    local SUB
    SUB=$(printf "%02d" "${SID}")

    local DATA_FILES
    DATA_FILES=$(ls "${DATA_DIR}/${SID}"_*.mat 2>/dev/null | xargs -n1 basename | paste -sd "," -)

    if [ -z "${DATA_FILES}" ]; then
      echo "[WARN] No session files found for subject ${SID}, skip."
      continue
    fi

    local EXP_DIR="${CFG_DIR}/sub${SUB}"
    mkdir -p "${EXP_DIR}"

    local LOG_FILE="${EXP_DIR}/sub${SUB}_seed3sessions.log"

    # 已存在则跳过，避免重复计算
    if [ -f "${LOG_FILE}" ]; then
      echo "[SKIP] sub${SUB} already finished: ${LOG_FILE}"
      continue
    fi

    echo "[RUN] config(kr=${KR}, eval=${ETK}) | sub${SUB} | files=${DATA_FILES}"

    python train.py \
      --data_dir "${DATA_DIR}" \
      --data_files "${DATA_FILES}" \
      --label_file "${LABEL_FILE}" \
      --window_size "${WINDOW_SIZE}" \
      --overlap "${OVERLAP}" \
      --keep_rate "${KR}" \
      --train_topk_ratio "${TRAIN_TOPK}" \
      --eval_topk_ratio "${ETK}" \
      --feature_type "${FEATURE_TYPE}" \
      --normalize \
      --epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --lr "${LR}" \
      --max_windows_per_trial "${MAX_WINDOWS_PER_TRIAL}" \
      --k_folds "${KFOLDS}" \
      --patience "${PATIENCE}" \
      --save_dir "${EXP_DIR}/checkpoints" \
      > "${LOG_FILE}" 2>&1

    echo "[DONE] sub${SUB}"
  done
}

# 跑剩余 5 组（不跑 ours: 0.75 + 0.5）
run_one_config 1.0 1.0
run_one_config 1.0 0.5
run_one_config 1.0 0.25
run_one_config 0.75 1.0
run_one_config 0.75 0.25

echo "All remaining ablation configs finished."