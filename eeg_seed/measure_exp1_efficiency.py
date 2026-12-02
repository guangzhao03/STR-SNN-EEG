"""Measure FR/SOPs/Latency for Exp1 methods (shared keep_rate=0.75)."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import subprocess
import sys

METHODS = {
    "M1": "str_style",
    "M2": "eeg_cb",
    "M4": "eeg_cb_temp",
    "M5": "eeg_aware_full",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1_dir", type=str, default="./results/exp1_runs")
    ap.add_argument("--data_dir", type=str, default="./data/seed")
    ap.add_argument("--out_csv", type=str, default="./results/exp1_efficiency_summary.csv")
    ap.add_argument("--python", type=str, default=sys.executable)
    return ap.parse_args()


def main():
    args = parse_args()
    rows = []
    for tag, score_mode in METHODS.items():
        exp_dir = os.path.join(args.exp1_dir, tag)
        if not os.path.isdir(exp_dir):
            print(f"[SKIP] {tag}: no runs")
            continue
        sub_csv = os.path.join(args.out_csv.replace(".csv", f"_{tag}.csv"))
        cmd = [
            args.python, "measure_seed_efficiency.py",
            "--exp_dir", exp_dir,
            "--data_dir", args.data_dir,
            "--keep_rate", "0.75",
            "--T", "2",
            "--score_mode", score_mode,
            "--normalize",
            "--out_summary_csv", sub_csv,
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=False)
        if os.path.exists(sub_csv):
            with open(sub_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["method"] = tag
                    row["score_mode"] = score_mode
                    rows.append(row)

    if rows:
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {args.out_csv}")


if __name__ == "__main__":
    main()
