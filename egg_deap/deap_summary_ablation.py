import re
import csv
import argparse
from collections import defaultdict
from statistics import mean, stdev
from math import sqrt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, required=True, help="driver log path")
    ap.add_argument("--mode", type=str, required=True, choices=["str", "t"])
    ap.add_argument("--out_prefix", type=str, required=True)
    return ap.parse_args()


def extract_final_acc(block_text: str):
    patterns = [
        # 加上这行，匹配日志中的 "Mean Best Trial Acc (meanpool): 72.46%"
        r"Mean Best Trial Acc \(meanpool\):\s*([0-9.]+)%",

        # 备选：如果你想提取 topk 的结果，也可以加上这行（代码会从上往下匹配，匹配到第一个就返回）
        r"Mean Best Trial Acc \(topk\):\s*([0-9.]+)%",

        # 保留原来的格式以防万一
        r"Mean Best Trial Acc:\s*([0-9.]+)%",
        r"Mean Acc:\s*([0-9.]+)%",
        r"Final Mean Trial Acc:\s*([0-9.]+)%",
    ]
    for p in patterns:
        m = re.search(p, block_text)
        if m:
            return float(m.group(1))
    return None

def main():
    args = parse_args()

    with open(args.log, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    if args.mode == "str":
        cfg_pat = r"===== DEAP \| label=(valence|arousal) \| keep_rate=([0-9.]+) ====="
    else:
        cfg_pat = r"===== DEAP \| label=(valence|arousal) \| T=([0-9]+) ====="

    subj_pat = r">>> subject=([0-9]+)"

    cfg_matches = list(re.finditer(cfg_pat, text))
    all_rows = []

    for cfg_idx, cfg_m in enumerate(cfg_matches):
        label = cfg_m.group(1)
        value = cfg_m.group(2)

        start = cfg_m.end()
        end = cfg_matches[cfg_idx + 1].start() if cfg_idx + 1 < len(cfg_matches) else len(text)
        cfg_text = text[start:end]

        subj_matches = list(re.finditer(subj_pat, cfg_text))
        for s_idx, s_m in enumerate(subj_matches):
            sid = int(s_m.group(1))
            s_start = s_m.end()
            s_end = subj_matches[s_idx + 1].start() if s_idx + 1 < len(subj_matches) else len(cfg_text)
            run_text = cfg_text[s_start:s_end]

            acc = extract_final_acc(run_text)
            if acc is None:
                continue

            row = {
                "label": label,
                "subject_id": sid,
                "mode": args.mode,
                "value": value,
                "acc": acc,
            }
            all_rows.append(row)

    if not all_rows:
        raise RuntimeError("No valid results parsed from log.")

    subject_csv = args.out_prefix + "_subject.csv"
    with open(subject_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "subject_id", "mode", "value", "acc"])
        writer.writeheader()
        writer.writerows(all_rows)

    grouped = defaultdict(list)
    for r in all_rows:
        grouped[(r["label"], r["value"])].append(r["acc"])

    summary_rows = []
    for (label, value), vals in sorted(grouped.items()):
        n = len(vals)
        acc_mean = mean(vals)
        acc_std = stdev(vals) if n > 1 else 0.0
        acc_sem = acc_std / sqrt(n) if n > 0 else 0.0
        summary_rows.append({
            "label": label,
            "mode": args.mode,
            "value": value,
            "n_subjects": n,
            "acc_mean": round(acc_mean, 4),
            "acc_std": round(acc_std, 4),
            "acc_sem": round(acc_sem, 4),
        })

    summary_csv = args.out_prefix + "_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["label", "mode", "value", "n_subjects", "acc_mean", "acc_std", "acc_sem"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Saved:")
    print(" -", subject_csv)
    print(" -", summary_csv)

    print("\nSummary:")
    for r in summary_rows:
        tag = "keep_rate" if args.mode == "str" else "T"
        print(
            f"{r['label']} | {tag}={r['value']} | "
            f"Acc={r['acc_mean']:.2f}% ± {r['acc_sem']:.2f} (SEM), "
            f"Std={r['acc_std']:.2f}, n={r['n_subjects']}"
        )


if __name__ == "__main__":
    main()