#!/usr/bin/env bash
set -e

BASE_DIR="./seed15_runs"
TMP_FILE="./seed15_runs/_seed15_summary_tmp.txt"

rm -f "${TMP_FILE}"
touch "${TMP_FILE}"

echo "================ Per-subject results ================"

for SID in $(seq 1 15); do
  LOG_FILE="${BASE_DIR}/sub$(printf "%02d" ${SID})/sub$(printf "%02d" ${SID})_seed3sessions.log"

  if [ ! -f "${LOG_FILE}" ]; then
    echo "sub$(printf "%02d" ${SID}) : log not found"
    continue
  fi

  ACC_LINE=$(grep "Mean Acc:" "${LOG_FILE}" | tail -n 1)
  F1_LINE=$(grep "Mean Macro-F1:" "${LOG_FILE}" | tail -n 1)

  ACC=$(echo "${ACC_LINE}" | sed -E 's/.*Mean Acc: ([0-9.]+)%.*/\1/')
  F1=$(echo "${F1_LINE}" | sed -E 's/.*Mean Macro-F1: ([0-9.]+)%.*/\1/')

  echo "sub$(printf "%02d" ${SID}) | Acc=${ACC}% | Macro-F1=${F1}%"
  echo "${SID},${ACC},${F1}" >> "${TMP_FILE}"
done

echo
echo "================ Across-subject summary ================"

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