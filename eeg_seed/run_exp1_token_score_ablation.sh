#!/bin/bash
# Full Exp1: EEG-aware token score ablation (15 subjects x 4 methods)
#
# Formal protocol (do NOT use smoke settings):
#   max_epoch=80, patience=10, early_stopping=val trial-level Acc
# Smoke script run_smoke_sub01.sh uses patience=3 intentionally for quick checks only.
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_DIR="./data/seed"
SAVE_ROOT="./results/exp1_runs"
LOGITS_DIR="./results/logits"
RESULTS_DIR="./results"
EPOCHS=80
PATIENCE=10   # formal Exp1/Exp3; minimum 8 if compute-limited
K_FOLDS=5

mkdir -p "${SAVE_ROOT}" "${LOGITS_DIR}" "${RESULTS_DIR}/run_logs" "${RESULTS_DIR}/configs"

declare -A METHODS=(
  [M1]=str_style
  [M2]=eeg_cb
  [M4]=eeg_cb_temp
  [M5]=eeg_aware_full
)

run_one () {
  local sid="$1"
  local tag="$2"
  local score_mode="$3"
  local sub_dir="${SAVE_ROOT}/${tag}/sub$(printf '%02d' "${sid}")"
  local log_file="${RESULTS_DIR}/run_logs/${tag}_sub$(printf '%02d' "${sid}").log"

  if [ -f "${sub_dir}/results.json" ]; then
    echo "[SKIP] ${tag} subject ${sid} already finished"
    return 0
  fi

  local data_files
  data_files=$(find "${DATA_DIR}" -maxdepth 1 -type f -name "${sid}_*.mat" | sort | xargs -r -n 1 basename | paste -sd, -)
  if [ -z "${data_files}" ]; then
    echo "[ERROR] subject ${sid}: no data files" | tee -a "${log_file}"
    return 1
  fi

  local extra_args=()
  if [ "${score_mode}" = "eeg_cb_temp" ]; then
    extra_args+=(--save_logits --logits_dir "${LOGITS_DIR}")
  fi

  mkdir -p "${sub_dir}"
  echo ">>> ${tag} subject ${sid} score_mode=${score_mode}"
  ${PYTHON} train.py \
    --data_dir "${DATA_DIR}" \
    --data_files "${data_files}" \
    --label_file label.mat \
    --subject_id "${sid}" \
    --protocol subject_dependent_5fold \
    --score_mode "${score_mode}" \
    --topk_mode raw_confidence \
    --T 2 \
    --keep_rate 0.75 \
    --eval_topk_ratio 0.25 \
    --train_topk_ratio 1.0 \
    --k_folds "${K_FOLDS}" \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --normalize \
    --results_dir "${RESULTS_DIR}" \
    --save_dir "${sub_dir}" \
    --run_tag "${tag}_sub$(printf '%02d' "${sid}")" \
    "${extra_args[@]}" \
    2>&1 | tee "${log_file}"
}

for tag in M1 M2 M4 M5; do
  mode="${METHODS[$tag]}"
  echo "=============================================================="
  echo "Exp1 ${tag} | score_mode=${mode}"
  echo "=============================================================="
  for sid in $(seq 1 15); do
    run_one "${sid}" "${tag}" "${mode}"
  done
done

echo "Exp1 training finished. Measuring efficiency..."
${PYTHON} measure_exp1_efficiency.py || true
echo "Aggregating Exp1..."
${PYTHON} aggregate_exp1_results.py
${PYTHON} check_leakage.py --logits_dir "${LOGITS_DIR}"

echo "=============================================================="
echo "Exp2: offline calibrated TopK (M4 logits, no retraining)"
echo "=============================================================="
${PYTHON} run_exp2_topk_calibration.py \
  --logits_dir "${LOGITS_DIR}" \
  --topk_ratio 0.25 \
  --out_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv"
${PYTHON} aggregate_exp2_results.py \
  --in_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv" \
  --out_csv "${RESULTS_DIR}/exp2_topk_calibration.csv" \
  --out_fig "./figures/exp2_calibration_ece_bar.pdf"

echo "Exp1 + Exp2 finished."

echo "=============================================================="
echo "Exp3: leave-one-session-out (chained if RUN_EXP3=1)"
echo "=============================================================="
if [ "${RUN_EXP3:-0}" = "1" ]; then
  bash run_exp3_loso.sh
  ${PYTHON} collect_additional_expr.py --out_dir ./additional_expr
fi
