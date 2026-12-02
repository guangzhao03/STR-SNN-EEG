#!/bin/bash

DATA_DIR="./data/seed"
SAVE_ROOT="./seed15_str_ablation_subject_v2"

SUBJECTS=$(seq 1 15)
TRAIN_TOPK="1.0"
KEEP_RATES=("1.0" "0.75" "0.5" "0.25")
EVAL_TOPKS=("1.0" "0.75" "0.5" "0.25")
T="2"

mkdir -p "${SAVE_ROOT}"

run_one_subject () {
  local sid="$1"
  local kr="$2"
  local etopk="$3"
  local exp_dir="$4"

  local sub_dir
  sub_dir="${exp_dir}/sub$(printf "%02d" "${sid}")"
  mkdir -p "${sub_dir}"

  local log_file
  log_file="${sub_dir}/train.log"

  local data_files
  data_files=$(find "${DATA_DIR}" -maxdepth 1 -type f -name "${sid}_*.mat" | sort | xargs -r -n 1 basename | paste -sd, -)

  echo ">>> subject ${sid}"
  echo "    save_dir=${sub_dir}"
  echo "    data_files=${data_files}"

  if [ -z "${data_files}" ]; then
    echo "[ERROR] subject ${sid}: no data files found" | tee -a "${exp_dir}/driver_errors.log"
    return 0
  fi

  # 已完成则跳过
  if [ -f "${log_file}" ] && grep -q "===== Final CV Summary =====" "${log_file}"; then
    echo "[SKIP] subject ${sid} already finished"
    return 0
  fi

  {
    echo "=============================================================="
    echo "subject=${sid}"
    echo "keep_rate=${kr}"
    echo "eval_topk=${etopk}"
    echo "T=${T}"
    echo "data_files=${data_files}"
    echo "save_dir=${sub_dir}"
    echo "=============================================================="
    python train.py \
      --data_dir "${DATA_DIR}" \
      --data_files "${data_files}" \
      --label_file label.mat \
      --window_size 16 \
      --overlap 8 \
      --batch_size 32 \
      --epochs 80 \
      --lr 5e-4 \
      --keep_rate "${kr}" \
      --T "${T}" \
      --max_windows_per_trial 4 \
      --train_topk_ratio "${TRAIN_TOPK}" \
      --eval_topk_ratio "${etopk}" \
      --k_folds 5 \
      --feature_type de_LDS \
      --normalize \
      --save_dir "${sub_dir}"
  } > "${log_file}" 2>&1

  local code=$?
  if [ ${code} -ne 0 ]; then
    echo "[ERROR] subject ${sid} failed with exit code ${code}" | tee -a "${exp_dir}/driver_errors.log"
  else
    echo "[DONE] subject ${sid}"
    grep -E "Mean Acc:|Mean Macro-F1:" "${log_file}" || true
  fi
  return 0
}

for kr in "${KEEP_RATES[@]}"; do
  for etopk in "${EVAL_TOPKS[@]}"; do
    tag_kr=${kr/./p}
    tag_et=${etopk/./p}
    exp_dir="${SAVE_ROOT}/seed15_train1p0_eval${tag_et}_kr${tag_kr}_T${T}"
    mkdir -p "${exp_dir}"

    echo "=============================================================="
    echo "SEED subject-level STR ablation | keep_rate=${kr} | eval_topk=${etopk} | T=${T}"
    echo "SAVE -> ${exp_dir}"
    echo "=============================================================="

    for sid in ${SUBJECTS}; do
      run_one_subject "${sid}" "${kr}" "${etopk}" "${exp_dir}"
    done
  done
done
