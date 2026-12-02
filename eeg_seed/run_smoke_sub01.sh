#!/bin/bash
# Smoke only: patience=3 for fast pipeline check. Formal Exp1 uses patience=10 (see run_exp1_token_score_ablation.sh).
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_DIR="./data/seed"
RESULTS="./results/smoke_sub01"
LOGITS="./results/logits_smoke"
EPOCHS="${SMOKE_EPOCHS:-5}"
KFOLDS="${SMOKE_KFOLDS:-2}"

mkdir -p "${RESULTS}" "${LOGITS}"

DATA_FILES=$(find "${DATA_DIR}" -maxdepth 1 -type f -name "1_*.mat" | sort | xargs -r -n 1 basename | paste -sd, -)
if [ -z "${DATA_FILES}" ]; then
  echo "[ERROR] No subject-1 data under ${DATA_DIR}"
  exit 1
fi

run_cfg () {
  local score_mode="$1"
  local tag="$2"
  local extra="${3:-}"
  local out="${RESULTS}/${tag}"
  mkdir -p "${out}"
  echo ">>> smoke ${tag} score_mode=${score_mode}"
  ${PYTHON} train.py \
    --data_dir "${DATA_DIR}" \
    --data_files "${DATA_FILES}" \
    --label_file label.mat \
    --subject_id 1 \
    --protocol subject_dependent_5fold \
    --score_mode "${score_mode}" \
    --topk_mode raw_confidence \
    --T 2 \
    --keep_rate 0.75 \
    --eval_topk_ratio 0.25 \
    --train_topk_ratio 1.0 \
    --k_folds "${KFOLDS}" \
    --epochs "${EPOCHS}" \
    --patience 3 \
    --normalize \
    --results_dir "${RESULTS}" \
    --save_dir "${out}" \
    --run_tag "${tag}" \
    ${extra} \
    2>&1 | tee "${out}/train.log"
}

run_cfg str_style M1_smoke
run_cfg eeg_aware_full M5_smoke "--save_logits --logits_dir ${LOGITS}"

echo ">>> Exp2 offline calibration"
${PYTHON} run_exp2_topk_calibration.py \
  --logits_dir "${LOGITS}" \
  --subject_id 1 \
  --out_csv "${RESULTS}/exp2_smoke.csv"

echo ">>> LOSO held-out session 0"
LOSO_OUT="${RESULTS}/loso_s0"
mkdir -p "${LOSO_OUT}"
${PYTHON} train.py \
  --data_dir "${DATA_DIR}" \
  --data_files "${DATA_FILES}" \
  --label_file label.mat \
  --subject_id 1 \
  --protocol leave_one_session_out \
  --heldout_session 0 \
  --score_mode str_style \
  --topk_mode raw_confidence \
  --T 2 --keep_rate 0.75 --eval_topk_ratio 0.25 \
  --epochs "${EPOCHS}" --patience 3 --normalize \
  --results_dir "${RESULTS}" \
  --save_dir "${LOSO_OUT}" \
  --run_tag loso_s0_L2 \
  2>&1 | tee "${LOSO_OUT}/train.log"

echo "Smoke test finished."
