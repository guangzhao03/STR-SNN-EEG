import os, re, glob, csv, argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, default="./kprate")
    ap.add_argument("--label", type=str, required=True, choices=["valence", "arousal"])
    ap.add_argument("--train_topk", type=str, required=True)  # folder name uses string
    ap.add_argument("--mode", type=str, default="meanpool", choices=["meanpool", "eval0.25", "eval0p25", "eval0.25_meanpool", "eval0.25_topk"])
    ap.add_argument("--keep_rates", type=str, default="0.25,0.5,0.75,1.0")
    ap.add_argument("--sops_csv", type=str, required=True,
                    help="e.g. ./kprate/sops_keep_rate_valence_meanpool.csv")
    ap.add_argument("--err", type=str, default="sem", choices=["sem", "std", "none"])
    ap.add_argument("--out_prefix", type=str, default=None)
    return ap.parse_args()


def kr_tag(kr: float) -> str:
    # keep consistent with your folder naming
    if abs(kr - 0.25) < 1e-9: return "0p25"
    if abs(kr - 0.5)  < 1e-9: return "0p5"
    if abs(kr - 0.75) < 1e-9: return "0p75"
    if abs(kr - 1.0)  < 1e-9: return "1p0"
    s = f"{kr:.2f}"
    return s.replace(".", "p")


def read_subject_accs_from_dir(exp_dir: str, label: str):
    logs = sorted(glob.glob(os.path.join(exp_dir, f"sub??_{label}_*.log")))
    if not logs:
        raise FileNotFoundError(f"No logs found under: {exp_dir}\nExpected: sub??_{label}_*.log")

    vals = []
    for fn in logs:
        with open(fn, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        m = re.findall(r"Mean Best Trial Acc:\s*([0-9.]+)%", txt)
        if not m:
            raise ValueError(f"Cannot find 'Mean Best Trial Acc' in {fn}")
        vals.append(float(m[-1]))
    vals = np.array(vals, dtype=np.float64)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1))
    sem = float(std / np.sqrt(len(vals)))
    return mean, std, sem, int(len(vals))


def load_rel_sops(sops_csv):
    # expects header from compute_sops.py:
    # keep_rate,tokens_N,firing_rate_mean_pct,sops_total,sops_linear,sops_attn_dot,sops_total_rel_to_kr1
    rel = {}
    with open(sops_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            kr = float(r["keep_rate"])
            rel_s = float(r["sops_total_rel_to_kr1"])
            rel[kr] = rel_s
    return rel


def pareto_frontier(xs, ys):
    """
    Minimize x, maximize y.
    Returns indices of the frontier points in order of increasing x.
    """
    order = np.argsort(xs)
    best_y = -1e18
    frontier = []
    for i in order:
        if ys[i] > best_y + 1e-12:
            frontier.append(i)
            best_y = ys[i]
    return frontier


def main():
    args = parse_args()
    keep_rates = [float(x.strip()) for x in args.keep_rates.split(",") if x.strip()]
    keep_rates = np.array(keep_rates, dtype=np.float64)

    rel_sops_map = load_rel_sops(args.sops_csv)

    means, stds, sems, rels = [], [], [], []
    for kr in keep_rates:
        tag = kr_tag(kr)
        exp_dir = os.path.join(args.base_dir, f"{args.label}_train{args.train_topk}_{args.mode}_kr{tag}")
        mean, std, sem, n = read_subject_accs_from_dir(exp_dir, args.label)
        means.append(mean)
        stds.append(std)
        sems.append(sem)

        if float(kr) not in rel_sops_map:
            raise KeyError(f"SOPs CSV missing keep_rate={kr}. Check {args.sops_csv}")
        rels.append(rel_sops_map[float(kr)])

    means = np.array(means, dtype=np.float64)
    stds  = np.array(stds, dtype=np.float64)
    sems  = np.array(sems, dtype=np.float64)
    rels  = np.array(rels, dtype=np.float64)

    yerr = None
    if args.err == "std":
        yerr = stds
    elif args.err == "sem":
        yerr = sems
    elif args.err == "none":
        yerr = None

    if args.out_prefix is None:
        args.out_prefix = os.path.join(
            args.base_dir,
            f"pareto_{args.label}_train{args.train_topk}_{args.mode}_xRelSOPs_yAcc_{args.err}"
        )

    # Pareto frontier indices
    frontier_idx = pareto_frontier(rels, means)

    # Plot
    plt.figure()
    if yerr is not None:
        plt.errorbar(rels, means, yerr=yerr, fmt="o", capsize=4, label="Configs")
    else:
        plt.plot(rels, means, "o", label="Configs")

    # annotate points
    for i, kr in enumerate(keep_rates):
        plt.annotate(f"kr={kr}", (rels[i], means[i]))

    # draw frontier
    fx = rels[frontier_idx]
    fy = means[frontier_idx]
    plt.plot(fx, fy, "-o", linewidth=2, label="Pareto frontier")

    plt.xlabel("Relative SOPs (normalized to keep_rate=1.0)")
    plt.ylabel(f"Accuracy (%) {'± '+args.err.upper() if args.err!='none' else ''}")
    plt.title(f"Pareto Frontier ({args.label}, train_topk={args.train_topk}, mode={args.mode})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(args.out_prefix + ".pdf")
    plt.savefig(args.out_prefix + ".svg")

    print("Saved:")
    print(" -", args.out_prefix + ".pdf")
    print(" -", args.out_prefix + ".svg")
    print("\nFrontier points (better: lower x, higher y):")
    for i in frontier_idx:
        print(f"  keep_rate={keep_rates[i]:.2f} | relSOPs={rels[i]:.4f} | acc={means[i]:.2f}%")

if __name__ == "__main__":
    main()
