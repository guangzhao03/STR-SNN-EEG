#!/bin/bash

ROOT="$1"          # e.g. ./seed15_str_ablation_subject_v2
OUT_ROOT="$2"      # e.g. ./seed15_str_efficiency_v2
E_AC_PJ="${3:-0.9}"

if [ -z "${ROOT}" ] || [ -z "${OUT_ROOT}" ]; then
  echo "Usage: bash run_seed15_efficiency_all_v2.sh <ROOT> <OUT_ROOT> [E_AC_PJ]"
  exit 1
fi

DATA_DIR="./data/seed"
LABEL_FILE="label.mat"

mkdir -p "${OUT_ROOT}"

parse_cfg () {
  local cfg="$1"

  KR=""
  T=""

  if [[ "${cfg}" =~ ^seed15_train([0-9p]+)_eval([0-9p]+)_kr([0-9p]+)_T([0-9]+)$ ]]; then
    KR="${BASH_REMATCH[3]//p/.}"
    T="${BASH_REMATCH[4]}"
    return 0
  fi

  if [[ "${cfg}" =~ ^seed15_T([0-9]+)_kr([0-9p]+)_eval([0-9p]+)$ ]]; then
    T="${BASH_REMATCH[1]}"
    KR="${BASH_REMATCH[2]//p/.}"
    return 0
  fi

  return 1
}

for cfg_dir in "${ROOT}"/*; do
  [ -d "${cfg_dir}" ] || continue

  cfg_name=$(basename "${cfg_dir}")
  parse_cfg "${cfg_name}" || {
    echo "[WARN] skip unknown config: ${cfg_name}"
    continue
  }

  out_cfg_dir="${OUT_ROOT}/${cfg_name}"
  mkdir -p "${out_cfg_dir}"

  echo "=============================================================="
  echo "Efficiency measure | cfg=${cfg_name} | keep_rate=${KR} | T=${T}"
  echo "SRC=${cfg_dir}"
  echo "OUT=${out_cfg_dir}"
  echo "=============================================================="

  for sub_dir in "${cfg_dir}"/sub*; do
    [ -d "${sub_dir}" ] || continue
    sid=$(basename "${sub_dir}")

    if [ ! -f "${sub_dir}/seed_fold1_best.pth" ]; then
      echo "[WARN] ${sid}: checkpoint missing, skip"
      continue
    fi

    out_fold_csv="${out_cfg_dir}/${sid}_fold.csv"
    out_summary_csv="${out_cfg_dir}/${sid}_summary.csv"
    out_log="${out_cfg_dir}/${sid}_eff.log"

    if [ -f "${out_summary_csv}" ]; then
      echo "[SKIP] ${cfg_name} ${sid} already measured"
      continue
    fi

    echo ">>> ${cfg_name} | ${sid}"

    python measure_seed_efficiency_ablation.py \
      --data_dir "${DATA_DIR}" \
      --label_file "${LABEL_FILE}" \
      --exp_dir "${sub_dir}" \
      --keep_rate "${KR}" \
      --T "${T}" \
      --feature_type de_LDS \
      --window_size 16 \
      --overlap 8 \
      --batch_size 32 \
      --normalize \
      --device cuda \
      --out_fold_csv "${out_fold_csv}" \
      --out_summary_csv "${out_summary_csv}" \
      > "${out_log}" 2>&1

    code=$?
    if [ ${code} -ne 0 ]; then
      echo "[ERROR] ${cfg_name} ${sid} failed" | tee -a "${out_cfg_dir}/driver_errors.log"
    fi
  done

  python aggregate_seed15_efficiency_v2.py \
    --eff_dir "${out_cfg_dir}" \
    --out_csv "${out_cfg_dir}/config_efficiency_summary.csv" \
    --e_ac_pj "${E_AC_PJ}"
done
