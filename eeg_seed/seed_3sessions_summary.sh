#!/usr/bin/env bash
set -e

BASE_DIR="./seed_kprate"
TRAIN_TOPK="1.0"
KEEP_RATES=("0.25" "0.5" "0.75" "1.0")

kr_tag () {
  case "$1" in
    0.25) echo "0p25" ;;
    0.5)  echo "0p5" ;;
    0.75) echo "0p75" ;;
    1.0)  echo "1p0" ;;
    *)    echo "${1/./p}" ;;
  esac
}

for KR in "${KEEP_RATES[@]}"; do
  TAG=$(kr_tag "${KR}")
  LOG_FILE="${BASE_DIR}/seed3sessions_train${TRAIN_TOPK}_meanpool_kr${TAG}/seed3sessions_meanpool.log"

  if [ ! -f "${LOG_FILE}" ]; then
    echo "===== keep_rate=${KR} ====="
    echo "Log file not found: ${LOG_FILE}"
    echo
    continue
  fi

  echo "===== keep_rate=${KR} ====="

  grep "Mean Acc:" "${LOG_FILE}" | tail -n 1
  grep "Mean Macro-F1:" "${LOG_FILE}" | tail -n 1
  echo
done