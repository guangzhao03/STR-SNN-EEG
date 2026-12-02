import re
import csv
import argparse


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, required=True, help="driver log path")
    ap.add_argument("--mode", type=str, required=True, choices=["str", "t"])
    ap.add_argument("--out_prefix", type=str, required=True)
    return ap.parse_args()


def fmt_num(x):
    return f"{x:.2f}" if x is not None else "NA"


def main():
    args = parse_args()

    with open(args.log, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    if args.mode == "str":
        cfg_pat = r"===== SEED \| keep_rate=([0-9.]+) ====="
    else:
        cfg_pat = r"===== SEED \| T=([0-9]+) ====="

    cfg_matches = list(re.finditer(cfg_pat, text))
    if not cfg_matches:
        raise RuntimeError("No config blocks found in log.")

    rows = []

    for i, m in enumerate(cfg_matches):
        value = m.group(1)
        start = m.end()
        end = cfg_matches[i + 1].start() if i + 1 < len(cfg_matches) else len(text)
        block = text[start:end]

        acc_m = re.search(
            r"(?:Across-subject\s+)?Mean Acc\s*[:=]\s*([0-9.]+)%\s*\|\s*Std\s*[:=]\s*([0-9.]+)%",
            block
        )
        f1_m = re.search(
            r"(?:Across-subject\s+)?Mean Macro-F1\s*[:=]\s*([0-9.]+)%\s*\|\s*Std\s*[:=]\s*([0-9.]+)%",
            block
        )

        if acc_m:
            acc_mean = float(acc_m.group(1))
            acc_std = float(acc_m.group(2))
        else:
            acc_mean, acc_std = None, None

        if f1_m:
            f1_mean = float(f1_m.group(1))
            f1_std = float(f1_m.group(2))
        else:
            f1_mean, f1_std = None, None

        if acc_m is None or f1_m is None:
            tag = "keep_rate" if args.mode == "str" else "T"
            print(f"[WARN] metrics not found for {tag}={value}")

        rows.append({
            "mode": args.mode,
            "value": value,
            "acc_mean": acc_mean,
            "acc_std": acc_std,
            "macro_f1_mean": f1_mean,
            "macro_f1_std": f1_std,
        })

    summary_csv = args.out_prefix + "_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["mode", "value", "acc_mean", "acc_std", "macro_f1_mean", "macro_f1_std"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:")
    print(" -", summary_csv)

    print("\nSummary:")
    for r in rows:
        tag = "keep_rate" if args.mode == "str" else "T"
        print(
            f"{tag}={r['value']} | "
            f"Acc={fmt_num(r['acc_mean'])}% ± {fmt_num(r['acc_std'])} (STD) | "
            f"Macro-F1={fmt_num(r['macro_f1_mean'])}% ± {fmt_num(r['macro_f1_std'])} (STD)"
        )


if __name__ == "__main__":
    main()