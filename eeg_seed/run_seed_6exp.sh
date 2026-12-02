#!/usr/bin/env bash
set -euo pipefail

# ========= 你自己改这几个 =========
PYTHON=python
TRAIN_SCRIPT=train.py
LOG_DIR=logs_seed_schemeB
CKPT_DIR=checkpoints_seed_schemeB

# 训练公共参数
DEVICE=0
EPOCHS=100
BATCH_SIZE=32
LR=1e-3
WEIGHT_DECAY=1e-4

# 方案B模型参数
EMBED_DIM=192
DEPTH=3
NUM_HEADS=6
T_STEPS=2

# 你的数据参数
IN_CHANNELS=310
WINDOW_SIZE=16
NUM_CLASSES=3

mkdir -p "${LOG_DIR}"
mkdir -p "${CKPT_DIR}"

run_exp () {
    local model_name="$1"
    local strategy="$2"
    local keep_rate="$3"
    local tag="$4"

    echo "===================================================="
    echo "Running: ${tag}"
    echo "model=${model_name}, strategy=${strategy}, keep_rate=${keep_rate}"
    echo "===================================================="

    CUDA_VISIBLE_DEVICES=${DEVICE} ${PYTHON} ${TRAIN_SCRIPT} \
        --model eeg_spikformer_str \
        --dataset SEED \
        --in_channels ${IN_CHANNELS} \
        --window_size ${WINDOW_SIZE} \
        --num_classes ${NUM_CLASSES} \
        --embed_dim ${EMBED_DIM} \
        --depth ${DEPTH} \
        --num_heads ${NUM_HEADS} \
        --T ${T_STEPS} \
        --keep_rate ${keep_rate} \
        --selection_strategy "${strategy}" \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR} \
        --weight_decay ${WEIGHT_DECAY} \
        --output_dir "${CKPT_DIR}/${tag}" \
        2>&1 | tee "${LOG_DIR}/${tag}.log"
}

# 6个实验
run_exp "SNN Dense"        "Meanpool only"      "1.0"  "seed_dense_meanpool"
run_exp "SNN Dense"        "Window TopK"        "1.0"  "seed_dense_window_topk"
run_exp "SNN Dense"        "Strong Window TopK" "1.0"  "seed_dense_strong_window_topk"
run_exp "SNN+STR-Pruner"   "Meanpool"           "0.75" "seed_pruner_meanpool"
run_exp "SNN+STR-Pruner"   "Window TopK"        "0.75" "seed_pruner_window_topk"
run_exp "SNN+STR-Pruner"   "Strong Window TopK" "0.75" "seed_pruner_strong_window_topk"

echo "All 6 experiments finished."