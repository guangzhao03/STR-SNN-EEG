import os
import re
import csv
import glob
import math
import argparse
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="root dir like ./seed15_str_ablation_subject_v2")
    ap.add_argument("--out_csv", type=str, required=True, help="output summary csv")
    return ap.parse_args()


def parse_one_log(log_file):
    if not os.path.exists(log_file):
        return None

    with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    acc_match = re.findall(r"Mean Acc:\s*([0-9.]+)%\s*\|\s*Std:\s*([0-9.]+)%", txt)
    f1_match = re.findall(r"Mean Macro-F1:\s*([0-9.]+)%\s*\|\s*Std:\s*([0-9.]+)%", txt)

    if not acc_match or not f1_match:
        return None

    acc_mean, acc_std = map(float, acc_match[-1])
    f1_mean, f1_std = map(float, f1_match[-1])

    return {
        "acc_mean": acc_mean,
        "acc_std_cv": acc_std,
        "f1_mean": f1_mean,
        "f1_std_cv": f1_std,
    }


def parse_config_name(cfg_name):
    info = {
        "config_name": cfg_name,
        "train_topk_ratio": "",
        "eval_topk_ratio": "",
        "keep_rate": "",
        "T": "",
        "ablation_type": "",
    }

    m_str = re.match(r"seed15_train([0-9p]+)_eval([0-9p]+)_kr([0-9p]+)_T([0-9]+)$", cfg_name)
    if m_str:
        info["ablation_type"] = "STR"
        info["train_topk_ratio"] = m_str.group(1).replace("p", ".")
        info["eval_topk_ratio"] = m_str.group(2).replace("p", ".")
        info["keep_rate"] = m_str.group(3).replace("p", ".")
        info["T"] = m_str.group(4)
        return info

    m_t = re.match(r"seed15_T([0-9]+)_kr([0-9p]+)_eval([0-9p]+)$", cfg_name)
    if m_t:
        info["ablation_type"] = "T"
        info["T"] = m_t.group(1)
        info["keep_rate"] = m_t.group(2).replace("p", ".")
        info["eval_topk_ratio"] = m_t.group(3).replace("p", ".")
        info["train_topk_ratio"] = "1.0"
        return info

    return info


def mean_std_sem(arr):
    arr = np.array(arr, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return math.nan, math.nan, math.nan
    if n == 1:
        return float(arr.mean()), math.nan, math.nan
    std = float(arr.std(ddof=1))
    sem = float(std / np.sqrt(n))
    return float(arr.mean()), std, sem


def main():
    args = parse_args()

    config_dirs = sorted([p for p in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(p)])
    rows = []

    for cfg_dir in config_dirs:
        cfg_name = os.path.basename(cfg_dir)
        meta = parse_config_name(cfg_name)

        sub_dirs = sorted(glob.glob(os.path.join(cfg_dir, "sub*")))
        subject_results = []

        for sub_dir in sub_dirs:
            sub_name = os.path.basename(sub_dir)
            log_file = os.path.join(sub_dir, "train.log")
            parsed = parse_one_log(log_file)
            if parsed is None:
                continue
            subject_results.append((sub_name, parsed))

        accs = [x[1]["acc_mean"] for x in subject_results]
        f1s = [x[1]["f1_mean"] for x in subject_results]

        acc_mean, acc_std, acc_sem = mean_std_sem(accs)
        f1_mean, f1_std, f1_sem = mean_std_sem(f1s)

        row = {
            "config_name": cfg_name,
            "ablation_type": meta["ablation_type"],
            "train_topk_ratio": meta["train_topk_ratio"],
            "eval_topk_ratio": meta["eval_topk_ratio"],
            "keep_rate": meta["keep_rate"],
            "T": meta["T"],
            "n_subjects": len(subject_results),
            "acc_mean_pct": acc_mean,
            "acc_std_pct": acc_std,
            "acc_sem_pct": acc_sem,
            "macro_f1_mean_pct": f1_mean,
            "macro_f1_std_pct": f1_std,
            "macro_f1_sem_pct": f1_sem,
            "config_dir": cfg_dir,
        }
        rows.append(row)

    fieldnames = [
        "config_name",
        "ablation_type",
        "train_topk_ratio",
        "eval_topk_ratio",
        "keep_rate",
        "T",
        "n_subjects",
        "acc_mean_pct",
        "acc_std_pct",
        "acc_sem_pct",
        "macro_f1_mean_pct",
        "macro_f1_std_pct",
        "macro_f1_sem_pct",
        "config_dir",
    ]

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {args.out_csv}")
    print()

    for row in rows:
        print(
            f"{row['config_name']} | "
            f"n={row['n_subjects']} | "
            f"Acc={row['acc_mean_pct']:.2f}"
            + (f" ± {row['acc_std_pct']:.2f}" if not math.isnan(row["acc_std_pct"]) else "")
            + " | "
            f"Macro-F1={row['macro_f1_mean_pct']:.2f}"
            + (f" ± {row['macro_f1_std_pct']:.2f}" if not math.isnan(row["macro_f1_std_pct"]) else "")
        )


if __name__ == "__main__":
    main()
