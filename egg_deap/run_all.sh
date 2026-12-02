#!/bin/bash

# 遍历 1 到 32 个被试
for i in {1..32}
do
    echo "========================================"
    echo "开始训练被试 $i ..."
    echo "========================================"

    # 运行 Python 脚本，并把每个被试的日志单独保存 (例如: log_s1.txt, log_s2.txt)
    python train.py --subject_id $i --epochs 50 > log_s${i}.txt 2>&1
done

echo "所有 32 个被试训练完成！"