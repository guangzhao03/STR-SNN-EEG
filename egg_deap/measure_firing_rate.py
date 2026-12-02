import os, re, glob, argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, default="./kprate")
    ap.add_argument("--label", type=str, required=True, choices=["valence", "arousal"])
    ap.add_argument("--train_topk", type=str, required=True, help="e.g. 1.0 or 0.25 (string matches folder name)")
    ap.add_argument("--mode", type=str, default="meanpool", choices=["meanpool", "eval0.25"],
                    help="which experiment folders to read")
    ap.add_argument("--keep_rates", type=str, default="0.25,0.5,0.75,1.0")

    # y-axis error
    ap.add_argument("--err", type=str, default="sem", choices=["sem", "std"])

    # x-axis mode
    ap.add_argument("--x_mode", type=str, default="firing_rate", choices=["firing_rate", "latency"])
    ap.add_argument("--firing_rate_csv", type=str, default=None,
                    help="e.g. ./kprate/firing_rate_keep_rate_valence_meanpool.csv")
    ap.add_argument("--latency_csv", type=str, default=None,
                    help="e.g. ./kprate/latency_keep_rate.csv")

    ap.add_argument("--out_prefix", type=str, default=None, help="default auto")
    return ap.parse_args()


def kr_tag(kr: float) -> str:
    # 和你目录命名保持一致
    if abs(kr - 0.25) < 1e-9:
        return "0p25"
    if abs(kr - 0.5) < 1e-9:
        return "0p5"
    if abs(kr - 0.75) < 1e-9:
        return "0p75"
    if abs(kr - 1.0) < 1e-9:
        return "1p0"
    s = f"{kr:.2f}"
    return s.replace(".", "p")


def read_subject_accs_from_dir(exp_dir: str, label: str):
    logs = sorted(glob.glob(os.path.join(exp_dir, f"sub??_{label}_*.log")))
    if not logs:
        raise FileNotFoundError(f"No logs found in {exp_dir}")

    vals = []
    for fn in logs:
        with open(fn, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        m = re.findall(r"Mean Best Trial Acc:\s*([0-9.]+)%", txt)
        if not m:
            raise ValueError(f"Cannot find Mean Best Trial Acc in {fn}")
        vals.append(float(m[-1]))
    return np.array(vals, dtype=np.float64)


def parse_acc_curve(base_dir, label, train_topk, mode, keep_rates):
    means, stds, sems = [], [], []
    for kr in keep_rates:
        tag = kr_tag(kr)
        exp_dir = os.path.join(base_dir, f"{label}_train{train_topk}_{mode}_kr{tag}")
        vals = read_subject_accs_from_dir(exp_dir, label)
        means.append(vals.mean())
        stds.append(vals.std(ddof=1))
        sems.append(vals.std(ddof=1) / np.sqrt(len(vals)))
    return np.array(means), np.array(stds), np.array(sems)


def load_firing_rate_csv(fr_csv):
    """
    expect header:
    keep_rate,firing_rate_mean_pct,firing_rate_std_pct,firing_rate_sem_pct,n_subjects
    """
    data = {}
    with open(fr_csv, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx = {k: i for i, k in enumerate(header)}
        need = ["keep_rate", "firing_rate_mean_pct", "firing_rate_std_pct", "firing_rate_sem_pct"]
        for k in need:
            if k not in idx:
                raise ValueError(f"firing_rate_csv missing column: {k}\nHeader={header}")

        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split(",")
            kr = float(parts[idx["keep_rate"]])
            m = float(parts[idx["firing_rate_mean_pct"]])
            s = float(parts[idx["firing_rate_std_pct"]])
            se = float(parts[idx["firing_rate_sem_pct"]])
            data[kr] = (m, s, se)
    return data


def load_latency_csv(lat_csv):
    """
    Your csv screenshot header:
    keep_rate,last_kept_ratio,latency_mean_ms,latency_std_ms
    """
    data = {}
    with open(lat_csv, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        idx = {k: i for i, k in enumerate(header)}
        need = ["keep_rate", "latency_mean_ms", "latency_std_ms"]
        for k in need:
            if k not in idx:
                raise ValueError(f"latency_csv missing column: {k}\nHeader={header}")

        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split(",")
            kr = float(parts[idx["keep_rate"]])
            m = float(parts[idx["latency_mean_ms"]])
            s = float(parts[idx["latency_std_ms"]])
            data[kr] = (m, s)
    return data


def main():
    args = parse_args()
    keep_rates = [float(x.strip()) for x in args.keep_rates.split(",") if x.strip()]
    keep_rates = np.array(keep_rates, dtype=np.float64)

    means, stds, sems = parse_acc_curve(args.base_dir, args.label, args.train_topk, args.mode, keep_rates)
    yerr = sems if args.err == "sem" else stds

    if args.out_prefix is None:
        args.out_prefix = os.path.join(args.base_dir, f"{args.label}_train{args.train_topk}_{args.mode}_{args.err}")

    # ---------- 1) acc vs keep_rate ----------
    plt.figure()
    plt.errorbar(keep_rates, means, yerr=yerr, marker="o", capsize=4)
    plt.xlabel("keep_rate")
    plt.ylabel(f"Across-subject Mean Best Trial Acc (%) ± {args.err.upper()}")
    title_mode = "meanpool" if args.mode == "meanpool" else "eval_topk=0.25"
    plt.title(f"{args.label.capitalize()} (train_topk={args.train_topk}, eval={title_mode})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_prefix + "_acc_vs_keep_rate.pdf")
    plt.savefig(args.out_prefix + "_acc_vs_keep_rate.svg")

    # ---------- 2) Pareto: X vs acc ----------
    plt.figure()

    if args.x_mode == "firing_rate":
        if args.firing_rate_csv is None:
            raise ValueError("--firing_rate_csv is required when --x_mode firing_rate")

        fr = load_firing_rate_csv(args.firing_rate_csv)
        x_mean = []
        x_err = []
        for kr in keep_rates:
            if float(kr) not in fr:
                raise KeyError(f"Firing-rate CSV missing keep_rate={kr}")
            m, s, se = fr[float(kr)]
            x_mean.append(m)
            x_err.append(se if args.err == "sem" else s)

        x_mean = np.array(x_mean, dtype=np.float64)
        x_err = np.array(x_err, dtype=np.float64)

        plt.errorbar(x_mean, means, xerr=x_err, yerr=yerr, marker="o", capsize=4)
        for i, kr in enumerate(keep_rates):
            plt.annotate(f"kr={kr}", (x_mean[i], means[i]))

        plt.xlabel(f"Spike Firing Rate (%) ± {args.err.upper()}")
        plt.ylabel(f"Acc (%) ± {args.err.upper()}")
        plt.title(f"Pareto: {args.label.capitalize()} ({title_mode})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(args.out_prefix + "_pareto_acc_vs_firing_rate.pdf")
        plt.savefig(args.out_prefix + "_pareto_acc_vs_firing_rate.svg")

    else:
        # latency mode (optional)
        if args.latency_csv is None:
            raise ValueError("--latency_csv is required when --x_mode latency")

        lat = load_latency_csv(args.latency_csv)
        x_mean = []
        x_err = []
        for kr in keep_rates:
            if float(kr) not in lat:
                raise KeyError(f"Latency CSV missing keep_rate={kr}")
            m, s = lat[float(kr)]
            x_mean.append(m)
            x_err.append(s)

        x_mean = np.array(x_mean, dtype=np.float64)
        x_err = np.array(x_err, dtype=np.float64)

        plt.errorbar(x_mean, means, xerr=x_err, yerr=yerr, marker="o", capsize=4)
        for i, kr in enumerate(keep_rates):
            plt.annotate(f"kr={kr}", (x_mean[i], means[i]))

        plt.xlabel("Latency (ms) ± STD")
        plt.ylabel(f"Acc (%) ± {args.err.upper()}")
        plt.title(f"Pareto: {args.label.capitalize()} ({title_mode})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(args.out_prefix + "_pareto_acc_vs_latency.pdf")
        plt.savefig(args.out_prefix + "_pareto_acc_vs_latency.svg")

    print("Saved:")
    print(" -", args.out_prefix + "_acc_vs_keep_rate.pdf/.svg")
    if args.x_mode == "firing_rate":
        print(" -", args.out_prefix + "_pareto_acc_vs_firing_rate.pdf/.svg")
    else:
        print(" -", args.out_prefix + "_pareto_acc_vs_latency.pdf/.svg")


if __name__ == "__main__":
    main()