#!/bin/bash
# Pipeline: wait for Exp1 -> Exp2 -> Exp3 -> collect to additional_expr/
set -euo pipefail

PYTHON="${PYTHON:-python}"
cd "$(dirname "$0")"
RESULTS_DIR="./results"
LOGITS_DIR="./results/logits"
LOG_FILE="${RESULTS_DIR}/run_logs/pipeline_watcher.log"
ADDITIONAL_EXPR="./additional_expr"
EXPECTED_SUBJECT_RUNS=60
EXPECTED_M5_VAL=75
EXPECTED_EXP3=135

mkdir -p "${RESULTS_DIR}/run_logs" "${ADDITIONAL_EXPR}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG_FILE}"; }

count_runs() { find ./results/exp1_runs -name results.json 2>/dev/null | wc -l; }
count_logits() { ls ./results/logits/*M5_val.npz 2>/dev/null | wc -l; }
count_exp3() {
  local d="./results/exp3_runs"
  if [ ! -d "${d}" ]; then
    echo 0
    return
  fi
  find "${d}" -name results.json 2>/dev/null | wc -l
}

# ---- Phase 1: wait for Exp1 ----
log "Pipeline started. Phase 1: waiting for Exp1 (${EXPECTED_SUBJECT_RUNS} runs)..."

while true; do
  n_run=$(count_runs)
  n_log=$(count_logits)
  if [ "${n_run}" -ge "${EXPECTED_SUBJECT_RUNS}" ]; then
    log "Exp1 complete: runs=${n_run}, M5_val_logits=${n_log}"
    break
  fi
  if ! pgrep -f "run_exp1_token_score_ablation.sh" >/dev/null 2>&1 && [ "${n_run}" -gt 0 ]; then
    log "Exp1 driver stopped at runs=${n_run}. Waiting 60s for stragglers..."
    sleep 60
    n_run=$(count_runs)
    if [ "${n_run}" -ge "${EXPECTED_SUBJECT_RUNS}" ] || [ "${n_run}" -eq "$(count_runs)" ]; then
      log "Proceeding with runs=${n_run}"
      break
    fi
  fi
  log "Exp1 progress: runs=${n_run}/${EXPECTED_SUBJECT_RUNS}, M5_val=${n_log}/${EXPECTED_M5_VAL}"
  sleep 300
done

# ---- Phase 2: Exp2 ----
if [ ! -f "${RESULTS_DIR}/exp2_topk_calibration.csv" ]; then
  log "Phase 2: Exp1 post-process + Exp2 offline TopK..."
  ${PYTHON} measure_exp1_efficiency.py || true
  ${PYTHON} aggregate_exp1_results.py || true
  ${PYTHON} check_leakage.py --logits_dir "${LOGITS_DIR}" || true
  ${PYTHON} run_exp2_topk_calibration.py \
    --logits_dir "${LOGITS_DIR}" \
    --topk_ratio 0.25 \
    --out_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv"
  ${PYTHON} aggregate_exp2_results.py \
    --in_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv" \
    --out_csv "${RESULTS_DIR}/exp2_topk_calibration.csv" \
    --out_fig "./figures/exp2_calibration_ece_bar.pdf"
  log "Exp2 finished."
else
  log "Exp2 summary exists, skip."
fi

# ---- Phase 3: Exp3 LOSO ----
n_exp3=$(count_exp3)
if [ "${n_exp3}" -lt "${EXPECTED_EXP3}" ]; then
  log "Phase 3: Exp3 LOSO (${n_exp3}/${EXPECTED_EXP3} done, launching full run)..."
  bash run_exp3_loso.sh 2>&1 | tee -a "${LOG_FILE}"
else
  log "Exp3 already complete (${n_exp3} cases)."
  ${PYTHON} aggregate_exp3_results.py || true
fi

# ---- Phase 4: collect to additional_expr ----
log "Phase 4: collecting summaries to ${ADDITIONAL_EXPR}..."
${PYTHON} collect_additional_expr.py --out_dir "${ADDITIONAL_EXPR}"

log "Pipeline complete. Final outputs:"
log "  ${ADDITIONAL_EXPR}/exp1_token_score_ablation.csv"
log "  ${ADDITIONAL_EXPR}/exp2_topk_calibration.csv"
log "  ${ADDITIONAL_EXPR}/exp3_seed_leave_one_session_out.csv"
