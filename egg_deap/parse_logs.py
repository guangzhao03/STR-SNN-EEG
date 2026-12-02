import os
import re
import numpy as np

def parse_all_logs(log_dir='./'):
    best_acc_list = []

    # 遍历 1 到 32 号被试的日志
    for i in range(1, 33):
        log_file = os.path.join(log_dir, f'log_s{i}.txt')

        if not os.path.exists(log_file):
            print(f"警告: 找不到日志文件 {log_file}")
            continue

        subject_best_acc = 0.0
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                # 匹配日志中的 "Best Acc: XX.XX%"
                match = re.search(r'Best Acc:\s*([0-9.]+)', line)
                if match:
                    acc = float(match.group(1))
                    if acc > subject_best_acc:
                        subject_best_acc = acc

        if subject_best_acc > 0:
            best_acc_list.append(subject_best_acc)
            print(f"Subject {i:02d} Best Acc: {subject_best_acc:.2f}%")
        else:
            print(f"Subject {i:02d} 未找到准确率数据")

    if best_acc_list:
        mean_acc = np.mean(best_acc_list)
        std_acc = np.std(best_acc_list)
        print("="*40)
        print(f"全部 {len(best_acc_list)} 个被试统计结果:")
        print(f"平均准确率 (Mean): {mean_acc:.2f}%")
        print(f"标准差 (Std):      {std_acc:.2f}%")
        print("="*40)
    else:
        print("没有成功解析到任何准确率数据，请检查日志文件内容。")

if __name__ == '__main__':
    # 假设日志文件和这个脚本在同一个目录下
    parse_all_logs('./')