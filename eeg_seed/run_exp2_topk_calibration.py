"""Offline Exp2: calibrated entropy TopK from saved M4 logits."""

from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List

import numpy as np

from calibration import (
    TAU_GRID,
    aggregate_trial_logits_topk,
    aggregate_val_trial_logits_for_tau_learning,
    compute_window_topk_scores,
    evaluate_trial_predictions,
    learn_temperature,
    normalized_entropy,
    softmax_np,
)
from eval_utils import group_records_by_trial


def load_logits_npz(path: str) -> List[Dict]:
    data = np.load(path, allow_pickle=True)
    records = []
    n = len(data["trial_id"])
    for i in range(n):
        records.append(
            {
                "trial_id": int(data["trial_id"][i]),
                "window_id": int(data["window_id"][i]),
                "y_true": int(data["y_true"][i]),
                "window_logits": data["window_logits"][i],
            }
        )
    return records


def eval_topk_mode_on_test(
    test_records: List[Dict],
    topk_mode: str,
    topk_ratio: float,
    tau: float,
) -> Dict[str, float]:
    grouped = group_records_by_trial(test_records)
    y_true, z_trials = [], []
    sel_entropy, sel_conf, sel_count = [], [], []

    for tid in sorted(grouped.keys()):
        trial_recs = grouped[tid]
        w_logits = np.stack([r["window_logits"] for r in trial_recs], axis=0)
        if topk_mode == "mean_pool" or topk_ratio >= 1.0:
            z_trial = w_logits.mean(axis=0)
            probs = softmax_np(w_logits, tau=tau)
            sel_entropy.append(normalized_entropy(probs).mean())
            sel_conf.append(probs.max(axis=1).mean())
            sel_count.append(len(w_logits))
        else:
            z_trial, selected = aggregate_trial_logits_topk(
                w_logits, topk_ratio=topk_ratio, tau=tau, topk_mode=topk_mode
            )
            probs = softmax_np(w_logits[selected], tau=tau)
            sel_entropy.append(normalized_entropy(probs).mean())
            sel_conf.append(probs.max(axis=1).mean())
            sel_count.append(len(selected))
        y_true.append(trial_recs[0]["y_true"])
        z_trials.append(z_trial)

    metrics = evaluate_trial_predictions(y_true, np.stack(z_trials, axis=0), tau=tau)
    metrics["selected_entropy_mean"] = float(np.mean(sel_entropy))
    metrics["selected_confidence_mean"] = float(np.mean(sel_conf))
    metrics["selected_window_count"] = float(np.mean(sel_count))
    return metrics


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits_dir", type=str, default="./results/logits")
    ap.add_argument("--subject_id", type=int, default=None)
    ap.add_argument("--topk_ratio", type=float, default=0.25)
    ap.add_argument("--method_tag", type=str, default="M4", help="Logits filename tag, e.g. M4")
    ap.add_argument("--out_csv", type=str, default="./results/exp2_topk_calibration_perfold.csv")
    return ap.parse_args()


def main():
    args = parse_args()
    pattern = os.path.join(args.logits_dir, f"seed_s*_fold*_{args.method_tag}_val.npz")
    val_files = sorted(glob.glob(pattern))
    if args.subject_id is not None:
        val_files = [f for f in val_files if f"_s{args.subject_id:02d}_" in f]

    rows = []
    tau_vals = []

    for val_path in val_files:
        base = os.path.basename(val_path).replace("_val.npz", "")
        test_path = os.path.join(args.logits_dir, base + "_test.npz")
        if not os.path.exists(test_path):
            print(f"Skip {base}: missing test logits")
            continue

        val_records = load_logits_npz(val_path)
        test_records = load_logits_npz(test_path)

        grouped_val = group_records_by_trial(val_records)
        val_recs_for_tau = []
        for tid in sorted(grouped_val.keys()):
            val_recs_for_tau.append(
                {
                    "y_true": grouped_val[tid][0]["y_true"],
                    "window_logits": np.stack([r["window_logits"] for r in grouped_val[tid]], axis=0),
                }
            )
        val_trial_logits, val_trial_labels = aggregate_val_trial_logits_for_tau_learning(
            val_recs_for_tau, topk_ratio=args.topk_ratio
        )
        tau, _ = learn_temperature(val_trial_logits, val_trial_labels, TAU_GRID)
        tau_vals.append(tau)

        for mode in ("raw_confidence", "calibrated_confidence", "calibrated_entropy"):
            use_tau = 1.0 if mode == "raw_confidence" else tau
            metrics = eval_topk_mode_on_test(test_records, mode, args.topk_ratio, use_tau)
            rows.append(
                {
                    "method": {"raw_confidence": "W1", "calibrated_confidence": "W2", "calibrated_entropy": "W3"}[mode],
                    "topk_mode": mode,
                    "tau_mean": use_tau,
                    "acc_mean": metrics["acc"],
                    "macrof1_mean": metrics["macro_f1"],
                    "ece_mean": metrics["ece"],
                    "nll_mean": metrics["nll"],
                    "brier_mean": metrics["brier"],
                    "selected_entropy_mean": metrics["selected_entropy_mean"],
                    "selected_confidence_mean": metrics["selected_confidence_mean"],
                    "source": base,
                }
            )
        print(f"{base}: tau={tau:.3f}")

    if not rows:
        print("No results.")
        return

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    import csv

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out_csv}")


if __name__ == "__main__":
    main()
