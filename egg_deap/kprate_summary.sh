#!/usr/bin/env bash
set -e

OUT_ROOT=./kprate/logs
TASK=$1   # valence 或 arousal

if [[ -z "$TASK" ]]; then
  echo "Usage: bash kprate_summary.sh valence"
  echo "   or: bash kprate_summary.sh arousal"
  exit 1
fi

for d in ${OUT_ROOT}/${TASK}_train*_eval*_kr*; do
  [[ -d "$d" ]] || continue
  RUN_TAG=$(basename "$d")

  # 根据 task 匹配日志
  if [[ "$TASK" == "valence" ]]; then
    PAT="${d}/sub??_valence.log"
  else
    PAT="${d}/sub??_arousal.log"
  fi

  # 有些目录可能还没跑完，跳过
  ls $PAT >/dev/null 2>&1 || { echo "[SKIP] ${RUN_TAG} (no logs)"; continue; }

  echo "===== ${RUN_TAG} ====="
  grep "Mean Best Trial Acc" $PAT \
  | awk -F'Acc: |% \\| Std: ' '{print $2}' \
  | awk '{sum+=$1; sumsq+=$1*$1; n+=1} END {mean=sum/n; std=sqrt(sumsq/n-mean*mean); printf("Across-subject mean = %.2f%%, std = %.2f%% (n=%d)\n\n", mean, std, n)}'
done