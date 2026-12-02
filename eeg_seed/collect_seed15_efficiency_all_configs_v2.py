import os
import re
import csv
import glob
import argparse


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="root like ./seed15_str_efficiency_v2")
    ap.add_argument("--out_csv", type=str, required=True)
    return ap.parse_args()


def parse_config_name(cfg_name):
    info = {
        "config_name": cfg_name,
        "ablation_type": "",
        "train_topk_ratio": "",
        "eval_topk_ratio": "",
        "keep_rate": "",
        "T": "",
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


def main():
    args = parse_args()

    cfg_dirs = sorted([p for p in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(p)])
    rows = []

    for cfg_dir in cfg_dirs:
        cfg_name = os.path.basename(cfg_dir)
        meta = parse_config_name(cfg_name)

        summary_csv = os.path.join(cfg_dir, "config_efficiency_summary.csv")
        if not os.path.exists(summary_csv):
            continue

        with open(summary_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            row = next(reader)

        out = {
            "config_name": cfg_name,
            "ablation_type": meta["ablation_type"],
            "train_topk_ratio": meta["train_topk_ratio"],
            "eval_topk_ratio": meta["eval_topk_ratio"],
            "keep_rate": meta["keep_rate"],
            "T": meta["T"],
            "n_subjects": row["n_subjects"],
            "fr_mean_pct": row["fr_mean_pct"],
            "fr_std_pct": row["fr_std_pct"],
            "fr_sem_pct": row["fr_sem_pct"],
            "sops_mean_k": row["sops_mean_k"],
            "sops_std_k": row["sops_std_k"],
            "sops_sem_k": row["sops_sem_k"],
            "energy_mean_uJ": row["energy_mean_uJ"],
            "energy_std_uJ": row["energy_std_uJ"],
            "energy_sem_uJ": row["energy_sem_uJ"],
            "latency_mean_ms": row["latency_mean_ms"],
            "latency_std_ms": row["latency_std_ms"],
            "latency_sem_ms": row["latency_sem_ms"],
            "config_dir": cfg_dir,
        }
        rows.append(out)

    fieldnames = [
        "config_name",
        "ablation_type",
        "train_topk_ratio",
        "eval_topk_ratio",
        "keep_rate",
        "T",
        "n_subjects",
        "fr_mean_pct",
        "fr_std_pct",
        "fr_sem_pct",
        "sops_mean_k",
        "sops_std_k",
        "sops_sem_k",
        "energy_mean_uJ",
        "energy_std_uJ",
        "energy_sem_uJ",
        "latency_mean_ms",
        "latency_std_ms",
        "latency_sem_ms",
        "config_dir",
    ]

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {args.out_csv}")
    for r in rows:
        print(
            f"{r['config_name']} | "
            f"FR={float(r['fr_mean_pct']):.3f}±{float(r['fr_std_pct']):.3f}% | "
            f"SOPs={float(r['sops_mean_k']):.3f}±{float(r['sops_std_k']):.3f}K | "
            f"Energy={float(r['energy_mean_uJ']):.6f}±{float(r['energy_std_uJ']):.6f}uJ | "
            f"Latency={float(r['latency_mean_ms']):.3f}±{float(r['latency_std_ms']):.3f}ms"
        )


if __name__ == "__main__":
    main()
