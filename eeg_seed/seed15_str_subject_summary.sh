#!/bin/bash
set -e

ROOT=./seed15_str_ablation_subject

echo "================ Subject-level STR Ablation Summary ================"

for exp_dir in ${ROOT}/*; do
  if [ ! -d "${exp_dir}" ]; then
    continue
  fi

  echo "--------------------------------------------------------------"
  echo "$(basename "${exp_dir}")"
  echo "--------------------------------------------------------------"

  python seed15_collect_subject_results.py --exp_dir "${exp_dir}"
done