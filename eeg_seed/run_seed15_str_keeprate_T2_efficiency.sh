#!/bin/bash

ROOT="./seed15_str_keeprate_T2_subject"
OUT_ROOT="./seed15_str_keeprate_T2_efficiency"
E_AC_PJ="0.9"

DATA_DIR="./data/seed"
LABEL_FILE="label.mat"

mkdir -p "${OUT_ROOT}"

KEEP_RATES=("1.0" "0.75" "0.5" "0.25")
T="2"

for kr in "${KEEP_RATES[@]}"; do
  tag_kr=${kr/./p}
  cfg_name="seed15_T2_eval0p5_kr${tag_kr}"
  cfg_dir="${ROOT}/${cfg_name}"
  out_cfg_dir="${OUT_ROOT}/${cfg_name}"

  mkdir -p "${out_cfg_dir}"

  echo "=============================================================="
  echo "Efficiency measure | cfg=${cfg_name} | keep_rate=${kr} | T=${T}"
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
      --keep_rate "${kr}" \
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