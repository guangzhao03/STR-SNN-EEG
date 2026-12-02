#!/bin/bash

# Run experiments for subjects 1 to 32

for subject_id in {1..32}
do
    echo "Running experiment for Subject $subject_id"

    # Experiment 1: Valence, keep_rate=1.0, TopK=1.0
    echo "Running Experiment 1 for Valence, keep_rate=1.0, TopK=1.0"
    python train.py \
      --subject_id $subject_id \
      --label_type valence \
      --keep_rate 1.0 \
      --train_topk_ratio 1.0 \
      --eval_topk_ratio 1.0 \
      --selection_name micro_mean_dense \
      --save_dir ./checkpoints/valence_kr1.0_trainTop1.0_evalTop1.0_sub${subject_id}

    # Experiment 2: Valence, keep_rate=0.5, TopK=1.0
    echo "Running Experiment 2 for Valence, keep_rate=0.5, TopK=1.0"
    python train.py \
      --subject_id $subject_id \
      --label_type valence \
      --keep_rate 0.5 \
      --train_topk_ratio 1.0 \
      --eval_topk_ratio 1.0 \
      --selection_name micro_mean_pruned \
      --save_dir ./checkpoints/valence_kr0.5_trainTop1.0_evalTop1.0_sub${subject_id}

    # Experiment 3: Arousal, keep_rate=1.0, TopK=1.0
    echo "Running Experiment 3 for Arousal, keep_rate=1.0, TopK=1.0"
    python train.py \
      --subject_id $subject_id \
      --label_type arousal \
      --keep_rate 1.0 \
      --train_topk_ratio 1.0 \
      --eval_topk_ratio 1.0 \
      --selection_name micro_mean_dense \
      --save_dir ./checkpoints/arousal_kr1.0_trainTop1.0_evalTop1.0_sub${subject_id}

    echo "Completed experiments for Subject $subject_id"
done