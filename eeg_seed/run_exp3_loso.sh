#!/bin/bash
# Exp3: SEED leave-one-session-out (L1/L2/L3 x 15 subjects x 3 sessions)
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_DIR="./data/seed"
SAVE_ROOT="./results/exp3_runs"
RESULTS_DIR="./results"
EPOCHS=80
PATIENCE=10

mkdir -p "${SAVE_ROOT}" "${RESULTS_DIR}/loso" "${RESULTS_DIR}/run_logs"

run_loso () {
  local sid="$1"
  local tag="$2"
  local score_mode="$3"
  local topk_mode="$4"
  local keep_rate="$5"
  local eval_topk="$6"
  local session="$7"
  local extra="${8:-}"

  local sub_dir="${SAVE_ROOT}/${tag}/sub$(printf '%02d' "${sid}")_s${session}"
  local log_file="${RESULTS_DIR}/run_logs/${tag}_sub$(printf '%02d' "${sid}")_s${session}.log"

  if [ -f "${sub_dir}/results.json" ]; then
    echo "[SKIP] ${tag} subject ${sid} session ${session}"
    return 0
  fi

  local data_files
  data_files=$(find "${DATA_DIR}" -maxdepth 1 -type f -name "${sid}_*.mat" | sort | xargs -r -n 1 basename | paste -sd, -)
  if [ -z "${data_files}" ]; then
    echo "[ERROR] subject ${sid}: no data files"
    return 1
  fi

  mkdir -p "${sub_dir}"
  echo ">>> Exp3 ${tag} subject ${sid} held-out session ${session}"
  ${PYTHON} train.py \
    --data_dir "${DATA_DIR}" \
    --data_files "${data_files}" \
    --label_file label.mat \
    --subject_id "${sid}" \
    --protocol leave_one_session_out \
    --heldout_session "${session}" \
    --score_mode "${score_mode}" \
    --topk_mode "${topk_mode}" \
    --T 2 \
    --keep_rate "${keep_rate}" \
    --eval_topk_ratio "${eval_topk}" \
    --train_topk_ratio 1.0 \
    --epochs "${EPOCHS}" \
    --patience "${PATIENCE}" \
    --normalize \
    --results_dir "${RESULTS_DIR}" \
    --save_dir "${sub_dir}" \
    --run_tag "${tag}_sub$(printf '%02d' "${sid}")_s${session}" \
    --loso_method_tag "${tag}" \
    --export_predictions \
    --predictions_dir "${RESULTS_DIR}/loso" \
    ${extra} \
    2>&1 | tee "${log_file}"
}

echo "=============================================================="
echo "Exp3 L1: Dense + MeanPool"
echo "=============================================================="
for sid in $(seq 1 15); do
  for session in 0 1 2; do
    run_loso "${sid}" "L1" "none" "mean_pool" "1.0" "1.0" "${session}"
  done
done

echo "=============================================================="
echo "Exp3 L2: STR-style + raw confidence TopK"
echo "=============================================================="
for sid in $(seq 1 15); do
  for session in 0 1 2; do
    run_loso "${sid}" "L2" "str_style" "raw_confidence" "0.75" "0.25" "${session}"
  done
done

echo "=============================================================="
echo "Exp3 L3: CB+Temp + calibrated entropy TopK"
echo "=============================================================="
for sid in $(seq 1 15); do
  for session in 0 1 2; do
    run_loso "${sid}" "L3" "eeg_cb_temp" "calibrated_entropy" "0.75" "0.25" "${session}" \
      "--learn_tau_on_val --temperature_scaling"
  done
done

echo "Exp3 training finished. Aggregating..."
${PYTHON} aggregate_exp3_results.py
echo "Exp3 done."
