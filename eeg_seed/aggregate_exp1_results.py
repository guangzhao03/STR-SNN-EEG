"""Aggregate Exp1 token score ablation results and plot Acc-SOPs trade-off."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

METHOD_MAP = {
    "M1": "str_style",
    "M2": "eeg_cb",
    "M4": "eeg_cb_temp",
    "M5": "eeg_aware_full",
}

METHOD_LABELS = {
    "M1": "M1 STR-style",
    "M2": "M2 CB-aware",
    "M4": "M4 CB+Temp",
    "M5": "M5 Full EEG-aware",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1_dir", type=str, default="./results/exp1_runs")
    ap.add_argument("--efficiency_csv", type=str, default="./results/exp1_efficiency_summary.csv")
    ap.add_argument("--out_csv", type=str, default="./results/exp1_token_score_ablation.csv")
    ap.add_argument("--out_fig", type=str, default="./figures/exp1_token_score_acc_sops.pdf")
    ap.add_argument("--energy_pj", type=float, default=0.9)
    return ap.parse_args()


def sem(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return 0.0
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def load_subject_results(exp1_dir: str, tag: str) -> List[Dict]:
    pattern = os.path.join(exp1_dir, tag, "sub*", "results.json")
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, "r", encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def load_efficiency(efficiency_csv: str) -> Dict[str, Dict]:
    if not os.path.exists(efficiency_csv):
        return {}
    out = {}
    with open(efficiency_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = row.get("method", "")
            mode = row.get("score_mode", tag)
            if tag:
                out[tag] = row
            if mode:
                out[mode] = row
    return out


def aggregate_method(tag: str, subject_rows: List[Dict], eff: Dict, energy_pj: float = 0.9) -> Dict:
    score_mode = METHOD_MAP[tag]
    test_accs = np.array([r["mean_test_acc"] for r in subject_rows], dtype=np.float64)
    test_f1s = np.array([r["mean_test_macro_f1"] for r in subject_rows], dtype=np.float64)

    eff_row = eff.get(tag, eff.get(score_mode, {}))
    fr = float(eff_row.get("fr_mean_percent", eff_row.get("fr_mean_pct", np.nan)))
    sops_k = float(eff_row.get("sops_analytic_mean_k", eff_row.get("sops_mean_k", np.nan)))
    sops_m = sops_k / 1000.0 if not np.isnan(sops_k) else np.nan
    latency = float(eff_row.get("latency_mean_ms", np.nan))
    latency_std = float(eff_row.get("latency_std_ms", np.nan))
    energy = sops_m * energy_pj if not np.isnan(sops_m) else np.nan
    if "energy_mean_uJ" in eff_row:
        energy = float(eff_row["energy_mean_uJ"])

    return {
        "method": tag,
        "score_mode": score_mode,
        "n_subjects": len(subject_rows),
        "acc_mean": float(test_accs.mean()),
        "acc_sem": sem(test_accs),
        "macrof1_mean": float(test_f1s.mean()),
        "macrof1_sem": sem(test_f1s),
        "fr_mean": fr,
        "fr_sem": float(eff_row.get("fr_std_percent", eff_row.get("fr_sem_pct", 0.0))) if eff_row else np.nan,
        "sops_mean": sops_m,
        "energy_mean": energy,
        "latency_mean": latency,
        "latency_std": latency_std,
    }


def plot_acc_sops(summary_rows: List[Dict], out_fig: str):
    os.makedirs(os.path.dirname(out_fig) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for row in summary_rows:
        tag = row["method"]
        ax.errorbar(
            row["sops_mean"],
            row["acc_mean"],
            xerr=None,
            yerr=row["acc_sem"],
            fmt="o",
            capsize=4,
            label=METHOD_LABELS.get(tag, tag),
        )
        ax.annotate(tag, (row["sops_mean"], row["acc_mean"]), textcoords="offset points", xytext=(4, 4), fontsize=9)
    ax.set_xlabel("SOPs (M)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Exp1: EEG-aware Token Score Ablation")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=200)
    plt.close(fig)
    print(f"Saved figure: {out_fig}")


def main():
    args = parse_args()
    eff = load_efficiency(args.efficiency_csv)

    summary_rows = []
    for tag in ("M1", "M2", "M4", "M5"):
        sub_rows = load_subject_results(args.exp1_dir, tag)
        if not sub_rows:
            print(f"[WARN] No results for {tag}")
            continue
        summary_rows.append(aggregate_method(tag, sub_rows, eff, energy_pj=args.energy_pj))

    if not summary_rows:
        print("No Exp1 results found.")
        return

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    fieldnames = list(summary_rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved {args.out_csv}")

    for row in summary_rows:
        print(
            f"{row['method']} ({row['score_mode']}): "
            f"Acc={row['acc_mean']:.2f}+/-{row['acc_sem']:.2f}% | "
            f"Macro-F1={row['macrof1_mean']:.2f}+/-{row['macrof1_sem']:.2f}% | "
            f"SOPs={row['sops_mean']}"
        )

    if all(not np.isnan(r.get("sops_mean", np.nan)) for r in summary_rows):
        plot_acc_sops(summary_rows, args.out_fig)
    else:
        print("[WARN] SOPs missing; run measure_exp1_efficiency.py first for figure.")


if __name__ == "__main__":
    main()
