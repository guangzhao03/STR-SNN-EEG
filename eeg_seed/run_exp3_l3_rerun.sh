#!/bin/bash
# Re-run Exp3 L3 only: eeg_cb_temp + calibrated_entropy (45 runs)
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_DIR="./data/seed"
SAVE_ROOT="./results/exp3_runs"
RESULTS_DIR="./results"
EPOCHS=80
PATIENCE=10

mkdir -p "${SAVE_ROOT}" "${RESULTS_DIR}/loso" "${RESULTS_DIR}/run_logs"

echo "Removing old L3 results..."
rm -rf "${SAVE_ROOT}/L3"
rm -f "${RESULTS_DIR}/loso"/predictions_s*_testsession*_L3.csv
rm -f "${RESULTS_DIR}/run_logs"/L3_*.log

run_loso () {
  local sid="$1"
  local session="$2"
  local sub_dir="${SAVE_ROOT}/L3/sub$(printf '%02d' "${sid}")_s${session}"
  local log_file="${RESULTS_DIR}/run_logs/L3_sub$(printf '%02d' "${sid}")_s${session}.log"

  local data_files
  data_files=$(find "${DATA_DIR}" -maxdepth 1 -type f -name "${sid}_*.mat" | sort | xargs -r -n 1 basename | paste -sd, -)
  if [ -z "${data_files}" ]; then
    echo "[ERROR] subject ${sid}: no data files"
    return 1
  fi

  mkdir -p "${sub_dir}"
  echo ">>> Exp3 L3 subject ${sid} held-out session ${session}"
  ${PYTHON} train.py \
    --data_dir "${DATA_DIR}" \
    --data_files "${data_files}" \
    --label_file label.mat \
    --subject_id "${sid}" \
    --protocol leave_one_session_out \
    --heldout_session "${session}" \
    --score_mode eeg_cb_temp \
    --topk_mode calibrated_entropy \
    --T 2 \
    --keep_rate 0.75 \
    --eval_topk_ratio 0.25 \
    --train_topk_ratio 1.0 \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --normalize \
    --results_dir "${RESULTS_DIR}" \
    --save_dir "${sub_dir}" \
    --run_tag "L3_sub$(printf '%02d' "${sid}")_s${session}" \
    --loso_method_tag L3 \
    --export_predictions \
    --predictions_dir "${RESULTS_DIR}/loso" \
    --learn_tau_on_val --temperature_scaling \
    2>&1 | tee "${log_file}"
}

echo "=============================================================="
echo "Exp3 L3 rerun: eeg_cb_temp + calibrated_entropy TopK"
echo "=============================================================="
for sid in $(seq 1 15); do
  for session in 0 1 2; do
    run_loso "${sid}" "${session}"
  done
done

echo "Aggregating Exp3..."
${PYTHON} aggregate_exp3_results.py
${PYTHON} collect_additional_expr.py --out_dir ./additional_expr
echo "L3 rerun done."
