#!/bin/bash
# M4 refresh: export logits -> Exp2 -> Exp1 efficiency -> aggregate -> collect
set -euo pipefail

PYTHON="${PYTHON:-python}"
cd "$(dirname "$0")"
LOGITS_DIR="./results/logits"
RESULTS_DIR="./results"
ADDITIONAL_EXPR="./additional_expr"
LOG="${RESULTS_DIR}/run_logs/m4_refresh.log"

mkdir -p "${RESULTS_DIR}/run_logs" "${LOGITS_DIR}" "${ADDITIONAL_EXPR}"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${LOG}"; }

log "Step 1: export M4 val/test logits from checkpoints..."
${PYTHON} export_exp1_logits.py \
  --exp1_dir ./results/exp1_runs/M4 \
  --logits_dir "${LOGITS_DIR}" \
  --score_mode eeg_cb_temp \
  --method_tag M4

log "Step 2: check logits leakage..."
${PYTHON} check_leakage.py --logits_dir "${LOGITS_DIR}"

log "Step 3: Exp2 offline TopK (M4 logits)..."
${PYTHON} run_exp2_topk_calibration.py \
  --logits_dir "${LOGITS_DIR}" \
  --method_tag M4 \
  --topk_ratio 0.25 \
  --out_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv"
${PYTHON} aggregate_exp2_results.py \
  --in_csv "${RESULTS_DIR}/exp2_topk_calibration_perfold.csv" \
  --out_csv "${RESULTS_DIR}/exp2_topk_calibration.csv" \
  --out_fig "./figures/exp2_calibration_ece_bar.pdf"

log "Step 4: Exp1 efficiency (M1-M5 SOPs/Energy/Latency)..."
${PYTHON} measure_exp1_efficiency.py
${PYTHON} aggregate_exp1_results.py

log "Step 5: collect to additional_expr..."
${PYTHON} collect_additional_expr.py --out_dir "${ADDITIONAL_EXPR}"

log "M4 refresh (logits + Exp2 + Exp1 efficiency) complete."
