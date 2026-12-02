#!/usr/bin/env bash
set -e

# 你已经跑完的 ours 放这里
OURS_BASE="./seed15_runs"

# 新补跑的 5 组放这里
ABL_BASE="./seed15_ablation"

TMP_DIR="./seed15_ablation/_summary_tmp"
mkdir -p "${TMP_DIR}"

kr_tag () {
  case "$1" in
    0.25) echo "0p25" ;;
    0.5)  echo "0p5" ;;
    0.75) echo "0p75" ;;
    1.0)  echo "1p0" ;;
    *)    echo "${1/./p}" ;;
  esac
}

topk_tag () {
  case "$1" in
    0.25) echo "0p25" ;;
    0.5)  echo "0p5" ;;
    1.0)  echo "1p0" ;;
    *)    echo "${1/./p}" ;;
  esac
}

summarize_one_config () {
  local NAME="$1"
  local KR="$2"
  local ETK="$3"
  local BASE="$4"

  local KR_TAG
  local ETK_TAG
  KR_TAG=$(kr_tag "${KR}")
  ETK_TAG=$(topk_tag "${ETK}")

  local TMP_FILE="${TMP_DIR}/tmp_kr${KR_TAG}_eval${ETK_TAG}.csv"
  rm -f "${TMP_FILE}"
  touch "${TMP_FILE}"

  echo "=============================================================="
  echo "${NAME} | keep_rate=${KR} | eval_topk=${ETK}"
  echo "=============================================================="

  # ours 特殊路径：./seed15_runs/subXX/
  if [ "${BASE}" = "${OURS_BASE}" ]; then
    for SID in $(seq 1 15); do
      local SUB
      SUB=$(printf "%02d" "${SID}")
      local LOG_FILE="${BASE}/sub${SUB}/sub${SUB}_seed3sessions.log"

      if [ ! -f "${LOG_FILE}" ]; then
        echo "sub${SUB} : log not found"
        continue
      fi

      local ACC_LINE F1_LINE ACC F1
      ACC_LINE=$(grep "Mean Acc:" "${LOG_FILE}" | tail -n 1)
      F1_LINE=$(grep "Mean Macro-F1:" "${LOG_FILE}" | tail -n 1)

      ACC=$(echo "${ACC_LINE}" | sed -E 's/.*Mean Acc: ([0-9.]+)%.*/\1/')
      F1=$(echo "${F1_LINE}" | sed -E 's/.*Mean Macro-F1: ([0-9.]+)%.*/\1/')

      echo "sub${SUB} | Acc=${ACC}% | Macro-F1=${F1}%"
      echo "${SID},${ACC},${F1}" >> "${TMP_FILE}"
    done
  else
    # 其余 5 组路径：./seed15_ablation/seed15_train1.0_evalXpX_krYpY/subXX/
    local CFG_DIR="${BASE}/seed15_train1.0_eval${ETK_TAG}_kr${KR_TAG}"

    for SID in $(seq 1 15); do
      local SUB
      SUB=$(printf "%02d" "${SID}")
      local LOG_FILE="${CFG_DIR}/sub${SUB}/sub${SUB}_seed3sessions.log"

      if [ ! -f "${LOG_FILE}" ]; then
        echo "sub${SUB} : log not found"
        continue
      fi

      local ACC_LINE F1_LINE ACC F1
      ACC_LINE=$(grep "Mean Acc:" "${LOG_FILE}" | tail -n 1)
      F1_LINE=$(grep "Mean Macro-F1:" "${LOG_FILE}" | tail -n 1)

      ACC=$(echo "${ACC_LINE}" | sed -E 's/.*Mean Acc: ([0-9.]+)%.*/\1/')
      F1=$(echo "${F1_LINE}" | sed -E 's/.*Mean Macro-F1: ([0-9.]+)%.*/\1/')

      echo "sub${SUB} | Acc=${ACC}% | Macro-F1=${F1}%"
      echo "${SID},${ACC},${F1}" >> "${TMP_FILE}"
    done
  fi

  echo
  awk -F',' '
  {
    acc_sum += $2;
    acc_sumsq += $2*$2;
    f1_sum += $3;
    f1_sumsq += $3*$3;
    n += 1;
  }
  END {
    if (n > 0) {
      acc_mean = acc_sum / n;
      acc_std = sqrt(acc_sumsq / n - acc_mean * acc_mean);
      f1_mean = f1_sum / n;
      f1_std = sqrt(f1_sumsq / n - f1_mean * f1_mean);

      printf("Across-subject Mean Acc = %.2f%% | Std = %.2f%% (n=%d)\n", acc_mean, acc_std, n);
      printf("Across-subject Mean Macro-F1 = %.2f%% | Std = %.2f%% (n=%d)\n", f1_mean, f1_std, n);
    } else {
      print("No valid subject results found.");
    }
  }
  ' "${TMP_FILE}"
  echo
}

summarize_one_config "Dense + MeanPool"             1.0  1.0  "${ABL_BASE}"
summarize_one_config "Dense + TopK"                 1.0  0.5  "${ABL_BASE}"
summarize_one_config "Dense + Strong TopK"          1.0  0.25 "${ABL_BASE}"
summarize_one_config "Light Pruning + MeanPool"     0.75 1.0  "${ABL_BASE}"
summarize_one_config "Light Pruning + TopK (Ours)"  0.75 0.5  "${OURS_BASE}"
summarize_one_config "Light Pruning + Strong TopK"  0.75 0.25 "${ABL_BASE}"