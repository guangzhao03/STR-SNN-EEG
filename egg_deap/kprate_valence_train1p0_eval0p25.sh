#!/usr/bin/env bash
set -e

DATA_DIR=./data/deap
OUT_ROOT=./kprate
EPOCHS=60
BATCH=64
LR=1e-3
PATIENCE=10
KFOLDS=5
WS=128
OV=0
MAXW=16

TASK=valence
TRAIN_TOPK=1.0
EVAL_TOPK=0.25
KEEP_LIST=("1.0" "0.75" "0.5" "0.25")

mkdir -p "${OUT_ROOT}/logs"

for kr in "${KEEP_LIST[@]}"; do
  KR_TAG=$(echo "$kr" | tr '.' 'p')   # 0.75 -> 0p75
  RUN_TAG="${TASK}_train${TRAIN_TOPK}_eval${EVAL_TOPK}_kr${KR_TAG}"
  RUN_DIR="${OUT_ROOT}/${RUN_TAG}"
  LOG_DIR="${OUT_ROOT}/logs/${RUN_TAG}"
  mkdir -p "${RUN_DIR}" "${LOG_DIR}"

  echo "===== RUN ${RUN_TAG} ====="

  for s in $(seq 1 32); do
    SUB=$(printf "%02d" "$s")
    SAVE_DIR="${RUN_DIR}/sub${SUB}"
    LOG_FILE="${LOG_DIR}/sub${SUB}_${TASK}.log"

    python train.py --data_dir "${DATA_DIR}" --subject_id "$s" --label_type "${TASK}" \
      --k_folds "${KFOLDS}" --epochs "${EPOCHS}" --batch_size "${BATCH}" --lr "${LR}" --patience "${PATIENCE}" \
      --normalize --max_windows_per_trial "${MAXW}" --window_size "${WS}" --overlap "${OV}" \
      --keep_rate "${kr}" --train_topk_ratio "${TRAIN_TOPK}" --eval_topk_ratio "${EVAL_TOPK}" \
      --save_dir "${SAVE_DIR}" \
      > "${LOG_FILE}" 2>&1

    echo "[DONE] sub${SUB} ${TASK} keep_rate=${kr}"
  done
done

echo "ALL DONE."