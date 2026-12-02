import os
import re
import glob
import argparse
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", type=str, required=True)
    return ap.parse_args()


def read_one_subject(sub_dir: str):
    log_files = sorted(glob.glob(os.path.join(sub_dir, "train.log")))
    if not log_files:
        log_files = sorted(glob.glob(os.path.join(sub_dir, "**", "*.log"), recursive=True))

    if not log_files:
        return None

    target = log_files[-1]
    with open(target, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    acc_match = re.findall(r"Mean Acc:\s*([0-9.]+)%\s*\|\s*Std:\s*([0-9.]+)%", txt)
    f1_match = re.findall(r"Mean Macro-F1:\s*([0-9.]+)%\s*\|\s*Std:\s*([0-9.]+)%", txt)

    if not acc_match or not f1_match:
        return None

    acc_mean, acc_std = map(float, acc_match[-1])
    f1_mean, f1_std = map(float, f1_match[-1])

    return {
        "acc_mean": acc_mean,
        "acc_std": acc_std,
        "f1_mean": f1_mean,
        "f1_std": f1_std,
        "log_file": target,
    }


def main():
    args = parse_args()

    sub_dirs = sorted(glob.glob(os.path.join(args.exp_dir, "sub*")))
    rows = []

    for sub_dir in sub_dirs:
        name = os.path.basename(sub_dir)
        result = read_one_subject(sub_dir)
        if result is None:
            print(f"{name} | NOT FOUND")
            continue
        rows.append((name, result))
        print(f"{name} | Acc={result['acc_mean']:.2f}% | Macro-F1={result['f1_mean']:.2f}%")

    if len(rows) == 0:
        print("No valid subject results found.")
        return

    accs = np.array([x[1]["acc_mean"] for x in rows], dtype=np.float64)
    f1s = np.array([x[1]["f1_mean"] for x in rows], dtype=np.float64)

    print()
    print(f"15-subject Mean Acc = {accs.mean():.2f}% | Std = {accs.std(ddof=1):.2f}% (n={len(accs)})")
    print(f"15-subject Mean Macro-F1 = {f1s.mean():.2f}% | Std = {f1s.std(ddof=1):.2f}% (n={len(f1s)})")


if __name__ == "__main__":
    main()