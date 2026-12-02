"""Aggregate Exp2 per-fold rows to summary mean±SEM and plot ECE/NLL bars."""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


def sem(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return 0.0
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", type=str, default="./results/exp2_topk_calibration_perfold.csv")
    ap.add_argument("--out_csv", type=str, default="./results/exp2_topk_calibration.csv")
    ap.add_argument("--out_fig", type=str, default="./figures/exp2_calibration_ece_bar.pdf")
    return ap.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.in_csv):
        print(f"Missing {args.in_csv}")
        return

    with open(args.in_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    grouped = defaultdict(list)
    for r in rows:
        grouped[r["method"]].append(r)

    summary = []
    for method in ("W1", "W2", "W3"):
        items = grouped.get(method, [])
        if not items:
            continue
        taus = [float(x["tau_mean"]) for x in items if method != "W1"]
        summary.append(
            {
                "method": method,
                "topk_mode": items[0]["topk_mode"],
                "tau_mean": float(np.mean(taus)) if taus else 1.0,
                "acc_mean": float(np.mean([float(x["acc_mean"]) for x in items])),
                "acc_sem": sem([float(x["acc_mean"]) for x in items]),
                "macrof1_mean": float(np.mean([float(x["macrof1_mean"]) for x in items])),
                "macrof1_sem": sem([float(x["macrof1_mean"]) for x in items]),
                "ece_mean": float(np.mean([float(x["ece_mean"]) for x in items])),
                "nll_mean": float(np.mean([float(x["nll_mean"]) for x in items])),
                "brier_mean": float(np.mean([float(x["brier_mean"]) for x in items])),
                "selected_entropy_mean": float(np.mean([float(x["selected_entropy_mean"]) for x in items])),
                "selected_confidence_mean": float(np.mean([float(x["selected_confidence_mean"]) for x in items])),
                "n_cases": len(items),
            }
        )

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {args.out_csv}")

    labels = [r["method"] for r in summary]
    ece = [r["ece_mean"] for r in summary]
    nll = [r["nll_mean"] for r in summary]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, ece, width, label="ECE")
    ax.bar(x + width / 2, nll, width, label="NLL")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Exp2: Calibration Metrics (W1/W2/W3)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out_fig) or ".", exist_ok=True)
    fig.savefig(args.out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved {args.out_fig}")


if __name__ == "__main__":
    main()
