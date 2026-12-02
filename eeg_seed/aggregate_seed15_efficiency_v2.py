import os
import csv
import math
import glob
import argparse
import numpy as np


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eff_dir", type=str, required=True, help="directory containing subXX_summary.csv")
    ap.add_argument("--out_csv", type=str, required=True, help="output aggregated csv")
    ap.add_argument("--e_ac_pj", type=float, default=0.9, help="energy per AC op in pJ")
    return ap.parse_args()


def read_one_csv(csv_file):
    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if len(rows) == 0:
        return None
    row = rows[0]

    # 兼容不同列名
    def get_value(candidates):
        for c in candidates:
            if c in row and row[c] != "":
                return float(row[c])
        return None

    fr = get_value([
        "fr_mean_pct", "mean_fr_pct", "FR_mean_pct", "mean_firing_rate_pct", "firing_rate_mean_pct"
    ])
    sops = get_value([
        "sops_mean_k", "mean_sops_k", "sops_analytic_mean_k", "mean_sops_analytic_k"
    ])
    latency = get_value([
        "latency_mean_ms", "mean_latency_ms"
    ])

    # 如果列名不完全一致，就模糊匹配
    if fr is None:
        for k, v in row.items():
            lk = k.lower()
            if "fr" in lk and "mean" in lk:
                fr = float(v)
                break
            if "firing" in lk and "rate" in lk and "mean" in lk:
                fr = float(v)
                break

    if sops is None:
        for k, v in row.items():
            lk = k.lower()
            if "sops" in lk and "mean" in lk:
                sops = float(v)
                break

    if latency is None:
        for k, v in row.items():
            lk = k.lower()
            if "latency" in lk and "mean" in lk:
                latency = float(v)
                break

    if fr is None or sops is None or latency is None:
        return None

    return {
        "fr_mean_pct": fr,
        "sops_mean_k": sops,
        "latency_mean_ms": latency,
    }


def mean_std_sem(x):
    x = np.array(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return math.nan, math.nan, math.nan
    if n == 1:
        return float(x.mean()), math.nan, math.nan
    std = float(x.std(ddof=1))
    sem = float(std / np.sqrt(n))
    return float(x.mean()), std, sem


def main():
    args = parse_args()

    subject_csvs = sorted(glob.glob(os.path.join(args.eff_dir, "sub*_summary.csv")))
    frs, sopss, lats = [], [], []

    for fn in subject_csvs:
        item = read_one_csv(fn)
        if item is None:
            continue
        frs.append(item["fr_mean_pct"])
        sopss.append(item["sops_mean_k"])
        lats.append(item["latency_mean_ms"])

    fr_mean, fr_std, fr_sem = mean_std_sem(frs)
    sops_mean, sops_std, sops_sem = mean_std_sem(sopss)
    lat_mean, lat_std, lat_sem = mean_std_sem(lats)

    # Energy Proxy (uJ/inf.) = SOPs(K) * 1000 * E_AC(pJ) / 1e6 = SOPs(K) * E_AC / 1000
    energy_mean = sops_mean * args.e_ac_pj / 1000.0 if not math.isnan(sops_mean) else math.nan
    energy_std = sops_std * args.e_ac_pj / 1000.0 if not math.isnan(sops_std) else math.nan
    energy_sem = sops_sem * args.e_ac_pj / 1000.0 if not math.isnan(sops_sem) else math.nan

    row = {
        "n_subjects": len(frs),
        "fr_mean_pct": fr_mean,
        "fr_std_pct": fr_std,
        "fr_sem_pct": fr_sem,
        "sops_mean_k": sops_mean,
        "sops_std_k": sops_std,
        "sops_sem_k": sops_sem,
        "energy_mean_uJ": energy_mean,
        "energy_std_uJ": energy_std,
        "energy_sem_uJ": energy_sem,
        "latency_mean_ms": lat_mean,
        "latency_std_ms": lat_std,
        "latency_sem_ms": lat_sem,
        "e_ac_pj": args.e_ac_pj,
    }

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(f"Saved: {args.out_csv}")
    print(
        f"n={row['n_subjects']} | "
        f"FR={row['fr_mean_pct']:.3f} ± {row['fr_std_pct']:.3f}% | "
        f"SOPs={row['sops_mean_k']:.3f} ± {row['sops_std_k']:.3f} K | "
        f"Energy={row['energy_mean_uJ']:.6f} ± {row['energy_std_uJ']:.6f} uJ | "
        f"Latency={row['latency_mean_ms']:.3f} ± {row['latency_std_ms']:.3f} ms"
    )


if __name__ == "__main__":
    main()
