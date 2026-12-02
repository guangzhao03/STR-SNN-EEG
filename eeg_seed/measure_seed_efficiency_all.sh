#!/usr/bin/env bash
set -e

python measure_seed_efficiency.py \
  --data_dir ./data/seed \
  --label_file label.mat \
  --exp_dir ./seed15_ablation/seed15_train1.0_eval1p0_kr1p0 \
  --keep_rate 1.0 \
  --feature_type de_LDS \
  --window_size 16 \
  --overlap 8 \
  --batch_size 32 \
  --normalize \
  --max_batches_eff 50 \
  --warmup 30 \
  --num_batches_lat 200 \
  --device cuda

python measure_seed_efficiency.py \
  --data_dir ./data/seed \
  --label_file label.mat \
  --exp_dir ./seed15_ablation/seed15_train1.0_eval0p25_kr1p0 \
  --keep_rate 1.0 \
  --feature_type de_LDS \
  --window_size 16 \
  --overlap 8 \
  --batch_size 32 \
  --normalize \
  --max_batches_eff 50 \
  --warmup 30 \
  --num_batches_lat 200 \
  --device cuda

python measure_seed_efficiency.py \
  --data_dir ./data/seed \
  --label_file label.mat \
  --exp_dir ./seed15_ablation/seed15_train1.0_eval1p0_kr0p75 \
  --keep_rate 0.75 \
  --feature_type de_LDS \
  --window_size 16 \
  --overlap 8 \
  --batch_size 32 \
  --normalize \
  --max_batches_eff 50 \
  --warmup 30 \
  --num_batches_lat 200 \
  --device cuda

python measure_seed_efficiency.py \
  --data_dir ./data/seed \
  --label_file label.mat \
  --exp_dir ./seed15_ablation/seed15_train1.0_eval0p25_kr0p75 \
  --keep_rate 0.75 \
  --feature_type de_LDS \
  --window_size 16 \
  --overlap 8 \
  --batch_size 32 \
  --normalize \
  --max_batches_eff 50 \
  --warmup 30 \
  --num_batches_lat 200 \
  --device cuda