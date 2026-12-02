#!/bin/bash
# Wait for Exp1 to finish (60 subject runs + 75 M5 val logits), then run Exp2.
set -euo pipefail

PYTHON="${PYTHON:-python}"
cd "$(dirname "$0")"
RESULTS_DIR="./results"
LOGITS_DIR="./results/logits"
LOG_FILE="${RESULTS_DIR}/run_logs/exp2_watcher.log"
EXPECTED_SUBJECT_RUNS=60
EXPECTED_M5_VAL=75

mkdir -p "${RESULTS_DIR}/run_logs"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"; }

count_runs() { find ./results/exp1_runs -name results.json 2>/dev/null | wc -l; }
count_logits() { ls ./results/logits/*M5_val.npz 2>/dev/null | wc -l; }

log "Exp2 watcher started. Waiting for Exp1 (${EXPECTED_SUBJECT_RUNS} runs, ${EXPECTED_M5_VAL} M5 val logits)..."

while true; do
  n_run=$(count_runs)
  n_log=$(count_logits)
  if [ "${n_run}" -ge "${EXPECTED_SUBJECT_RUNS}" ] && [ "${n_log}" -ge "${EXPECTED_M5_VAL}" ]; then
    log "Exp1 complete: runs=${n_run}, M5_val_logits=${n_log}"
    break
  fi
  # Also exit if exp1 driver finished but M5 still running - check driver log
  if ! pgrep -f "run_exp1_token_score_ablation.sh" >/dev/null 2>&1; then
    if [ "${n_run}" -ge "${EXPECTED_SUBJECT_RUNS}" ]; then
      log "Exp1 driver stopped. runs=${n_run}, M5_val_logits=${n_log}"
      if [ "${n_log}" -lt "${EXPECTED_M5_VAL}" ]; then
        log "WARN: expected ${EXPECTED_M5_VAL} M5 val logits, got ${n_log}. Proceeding anyway."
      fi
      break
    fi
  fi
  log "Progress: runs=${n_run}/${EXPECTED_SUBJECT_RUNS}, M5_val=${n_log}/${EXPECTED_M5_VAL}"
  sleep 300
done

if [ -f "${RESULTS_DIR}/exp2_topk_calibration.csv" ]; then
  log "Exp2 summary already exists. Skip."
  exit 0
fi

log "Running Exp1 post-processing (if needed)..."
${PYTHON} measure_exp1_efficiency.py || true
${PYTHON} aggregate_exp1_results.py || true
${PYTHON} check_leakage.py --logits_dir "${LOGITS_DIR}" || true

log "Running Exp2 offline calibration..."
${PYTHON} run_exp2_topk_calibration.py \
  --logits_dir "${LOGITS_DIR}" \
  --topk_ratio 0.25 \
  --out_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv" \
  2>&1 | tee -a "${LOG_FILE}"

${PYTHON} aggregate_exp2_results.py \
  --in_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv" \
  --out_csv "${RESULTS_DIR}/exp2_topk_calibration.csv" \
  --out_fig "./figures/exp2_calibration_ece_bar.pdf" \
  2>&1 | tee -a "${LOG_FILE}"

log "Exp2 finished. See ${RESULTS_DIR}/exp2_topk_calibration.csv"
