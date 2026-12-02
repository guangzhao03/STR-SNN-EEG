#!/usr/bin/env bash
set -euo pipefail

# 用法：
#   bash kprate_summary_meanpool.sh valence 1.0
#   bash kprate_summary_meanpool.sh arousal 0.25
LABEL="${1:-valence}"
TRAIN_TOPK="${2:-1.0}"

BASE_DIR="./kprate"
KEEP_RATES=("0.25" "0.5" "0.75" "1.0")

kr_tag () { echo "$1" | sed 's/\./p/g'; }

for kr in "${KEEP_RATES[@]}"; do
  KR_TAG="$(kr_tag "${kr}")"
  EXP_DIR="${BASE_DIR}/${LABEL}_train${TRAIN_TOPK}_meanpool_kr${KR_TAG}"
  echo "===== ${LABEL}_train${TRAIN_TOPK}_meanpool_kr${KR_TAG} ====="

  grep -H "Mean Best Trial Acc" "${EXP_DIR}"/sub??_"${LABEL}"_meanpool.log \
  | awk -F'Acc: |% \\| Std: ' '{print $2}' \
  | awk '{sum+=$1; sumsq+=$1*$1; n+=1} END {mean=sum/n; std=sqrt(sumsq/n-mean*mean); printf("Across-subject mean = %.2f%%, std = %.2f%% (n=%d)\\n\\n", mean, std, n)}'
done