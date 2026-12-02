#!/usr/bin/env bash
set -e

BASE_DIR="./seed_topk"
TRAIN_TOPK="1.0"

KEEP_RATES=("1.0" "0.75")
EVAL_TOPKS=("1.0" "0.5" "0.25")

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

for KR in "${KEEP_RATES[@]}"; do
  for ETK in "${EVAL_TOPKS[@]}"; do
    KR_TAG=$(kr_tag "${KR}")
    ETK_TAG=$(topk_tag "${ETK}")

    LOG_FILE="${BASE_DIR}/seed3sessions_train${TRAIN_TOPK}_eval${ETK_TAG}_kr${KR_TAG}/seed3sessions_eval${ETK_TAG}.log"

    echo "===== keep_rate=${KR}, eval_topk_ratio=${ETK} ====="

    if [ ! -f "${LOG_FILE}" ]; then
      echo "Log file not found: ${LOG_FILE}"
      echo
      continue
    fi

    grep "Mean Acc:" "${LOG_FILE}" | tail -n 1
    grep "Mean Macro-F1:" "${LOG_FILE}" | tail -n 1
    echo
  done
done