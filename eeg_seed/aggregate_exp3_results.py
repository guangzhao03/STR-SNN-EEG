"""Aggregate Exp3 LOSO results into summary CSV."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np


def sem(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return 0.0
    return float(x.std(ddof=1) / np.sqrt(len(x)))


METHOD_NAMES = {
    "L1": "Dense + MeanPool",
    "L2": "STR-style + raw TopK",
    "L3": "CB+Temp + calibrated entropy TopK",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp3_dir", type=str, default="./results/exp3_runs")
    ap.add_argument("--out_csv", type=str, default="./results/exp3_seed_leave_one_session_out.csv")
    ap.add_argument("--out_fig", type=str, default="./figures/exp3_loso_session_bar.pdf")
    return ap.parse_args()


def load_cases(exp3_dir: str):
    pattern = os.path.join(exp3_dir, "*", "sub*_s*", "results.json")
    cases = []
    for path in sorted(glob.glob(pattern)):
        with open(path, "r", encoding="utf-8") as f:
            r = json.load(f)
        tag = os.path.basename(os.path.dirname(os.path.dirname(path)))
        r["method_tag"] = tag
        r["method_name"] = METHOD_NAMES.get(tag, tag)
        if r.get("heldout_session") is not None:
            r["heldout_session"] = int(r["heldout_session"]) + 1  # 1-indexed for table
        cases.append(r)
    return cases


def main():
    args = parse_args()
    cases = load_cases(args.exp3_dir)
    if not cases:
        print("No Exp3 results found.")
        return

    per_method_session = defaultdict(lambda: defaultdict(list))
    per_method_all = defaultdict(list)

    for c in cases:
        tag = c["method_tag"]
        sess = c.get("heldout_session", 0)
        test_acc = c["folds"][0]["test_acc"] if c.get("folds") else c.get("mean_test_acc", 0)
        test_f1 = c["folds"][0]["test_macro_f1"] if c.get("folds") else c.get("mean_test_macro_f1", 0)
        per_method_session[tag][sess].append({"acc": test_acc, "f1": test_f1, **c})
        per_method_all[tag].append({"acc": test_acc, "f1": test_f1})

    summary_rows = []
    for tag in ("L1", "L2", "L3"):
        if tag not in per_method_all:
            continue
        all_accs = [x["acc"] for x in per_method_all[tag]]
        all_f1s = [x["f1"] for x in per_method_all[tag]]
        row = {
            "method": tag,
            "method_name": METHOD_NAMES[tag],
            "acc_mean": float(np.mean(all_accs)),
            "acc_sem": sem(all_accs),
            "macrof1_mean": float(np.mean(all_f1s)),
            "macrof1_sem": sem(all_f1s),
            "n_cases": len(all_accs),
        }
        for sess in (1, 2, 3):
            items = per_method_session[tag].get(sess, [])
            if items:
                row[f"heldout_s{sess}_acc_mean"] = float(np.mean([x["acc"] for x in items]))
                row[f"heldout_s{sess}_acc_sem"] = sem([x["acc"] for x in items])
            else:
                row[f"heldout_s{sess}_acc_mean"] = ""
                row[f"heldout_s{sess}_acc_sem"] = ""
        summary_rows.append(row)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved {args.out_csv}")

    try:
        import matplotlib.pyplot as plt

        labels = [r["method"] for r in summary_rows]
        x = np.arange(3)
        width = 0.25
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, sess in enumerate((1, 2, 3)):
            vals = [r.get(f"heldout_s{sess}_acc_mean", np.nan) for r in summary_rows]
            ax.bar(x + (i - 1) * width, vals, width, label=f"Held-out S{sess}")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Exp3: Leave-One-Session-Out")
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        os.makedirs(os.path.dirname(args.out_fig) or ".", exist_ok=True)
        fig.savefig(args.out_fig, dpi=200)
        plt.close(fig)
        print(f"Saved {args.out_fig}")
    except Exception as e:
        print(f"[WARN] figure skipped: {e}")


if __name__ == "__main__":
    main()
