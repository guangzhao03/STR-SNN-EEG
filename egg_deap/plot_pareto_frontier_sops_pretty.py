import os, re, glob, csv, argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, default="./kprate")
    ap.add_argument("--label", type=str, required=True, choices=["valence", "arousal"])
    ap.add_argument("--train_topk", type=str, required=True)   # folder name uses string
    ap.add_argument("--mode", type=str, default="meanpool",
                    choices=["meanpool", "eval0.25", "eval0p25", "eval0.25_meanpool", "eval0.25_topk"])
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
    # expects header:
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
    Returns indices of frontier points in increasing x order.
    """
    order = np.argsort(xs)
    best_y = -1e18
    frontier = []
    for i in order:
        if ys[i] > best_y + 1e-12:
            frontier.append(i)
            best_y = ys[i]
    return frontier


def setup_matplotlib_fonts():
    # Academic font preference: Times New Roman -> Arial -> DejaVu Sans fallback
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "Arial", "DejaVu Serif"]
    plt.rcParams["pdf.fonttype"] = 42  # embed fonts nicely
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"


def main():
    args = parse_args()
    setup_matplotlib_fonts()

    # ---- High-contrast "Nature/Science-ish" palette ----
    # deep blue + deep red + neutral gray
    COLOR_MAIN = "#1f77b4"   # deep blue
    COLOR_FRONTIER = "#0b3c5d"  # darker navy for frontier line
    COLOR_SWEET = "#d62728"  # deep red
    COLOR_TEXT = "#222222"
    SHADE_ALPHA = 0.18

    keep_rates = [float(x.strip()) for x in args.keep_rates.split(",") if x.strip()]
    keep_rates = np.array(keep_rates, dtype=np.float64)

    rel_sops_map = load_rel_sops(args.sops_csv)

    means, stds, sems, rels = [], [], [], []
    for kr in keep_rates:
        tag = kr_tag(kr)
        exp_dir = os.path.join(args.base_dir, f"{args.label}_train{args.train_topk}_{args.mode}_kr{tag}")
        mean, std, sem, n = read_subject_accs_from_dir(exp_dir, args.label)
        means.append(mean); stds.append(std); sems.append(sem)

        if float(kr) not in rel_sops_map:
            raise KeyError(f"SOPs CSV missing keep_rate={kr}. Check {args.sops_csv}")
        rels.append(rel_sops_map[float(kr)])

    means = np.array(means, dtype=np.float64)
    stds  = np.array(stds, dtype=np.float64)
    sems  = np.array(sems, dtype=np.float64)
    rels  = np.array(rels, dtype=np.float64)

    if args.err == "std":
        yerr = stds
        err_name = "STD"
    elif args.err == "sem":
        yerr = sems
        err_name = "SEM"
    else:
        yerr = None
        err_name = "None"

    if args.out_prefix is None:
        args.out_prefix = os.path.join(
            args.base_dir,
            f"pareto_pretty_{args.label}_train{args.train_topk}_{args.mode}_xRelSOPs_yAcc_shaded{args.err}"
        )

    # ---- Pareto frontier ----
    frontier_idx = pareto_frontier(rels, means)

    # ---- Sort points by x for nicer lines/shading ----
    order = np.argsort(rels)
    rels_s = rels[order]
    means_s = means[order]
    yerr_s = yerr[order] if yerr is not None else None
    keep_s = keep_rates[order]

    # ---- Sweet spot highlight rules ----
    # Valence: kr=0.5
    # Arousal: kr=0.25
    sweet_kr = 0.5 if args.label == "valence" else 0.25

    # find sweet index in sorted arrays (tolerant)
    sweet_pos = None
    for i, kr in enumerate(keep_s):
        if abs(kr - sweet_kr) < 1e-9:
            sweet_pos = i
            break

    # ---- Plot ----
    plt.figure(figsize=(6.6, 4.6))

    # shaded uncertainty band (NO cross error bars)
    if yerr_s is not None:
        plt.fill_between(
            rels_s,
            means_s - yerr_s,
            means_s + yerr_s,
            color=COLOR_MAIN,
            alpha=SHADE_ALPHA,
            linewidth=0
        )

    # main curve
    plt.plot(rels_s, means_s, "-o",
             color=COLOR_MAIN, linewidth=2.2,
             markersize=6.5, markerfacecolor=COLOR_MAIN,
             markeredgecolor="white", markeredgewidth=0.8,
             label=f"Accuracy (±{err_name})" if args.err != "none" else "Accuracy")

    # frontier curve
    fx = rels[frontier_idx]
    fy = means[frontier_idx]
    # order frontier by x
    f_order = np.argsort(fx)
    fx, fy = fx[f_order], fy[f_order]
    plt.plot(fx, fy, "-",
             color=COLOR_FRONTIER, linewidth=3.0,
             label="Pareto frontier")

    # annotate each point with keep_rate (带半透明白底，防止被粗线穿透)
    for x, y, kr in zip(rels_s, means_s, keep_s):
        plt.annotate(f"kr={kr:g}", (x, y),
                     textcoords="offset points",
                     xytext=(8, -14),  # <--- 修改了这里：把字挪到点的右下方，避开朝上的折线
                     fontsize=9, color="#333333", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)) # <--- 新增了白底
    # Sweet spot star highlight
    if sweet_pos is not None:
        sx = rels_s[sweet_pos]
        sy = means_s[sweet_pos]
        plt.scatter([sx], [sy],
                    s=320, marker="*", color=COLOR_SWEET,
                    edgecolors="white", linewidths=1.0,
                    zorder=10, label="Sweet spot")

        # Annotation text: user wanted "(Optimal: 0.5x SOPs)" style
        # Here x is relative SOPs; we show it directly.
        # Annotation text: 优化偏移位置，并增加半透明白色底板防止被线穿透
        plt.annotate(
            f"Optimal (kr={sweet_kr:g}): {sx:.2f}× SOPs",
            (sx, sy),
            textcoords="offset points",
            xytext=(15, 18), # <--- 修改这里：15表示向右，18表示向上，彻底避开下面的折线
            fontsize=11, color=COLOR_TEXT,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8) # 新增：加一层半透明白色背景垫底，极其高级
        )

    # Axes labels & title
    plt.xlabel("Relative SOPs (normalized to keep_rate=1.0)", fontsize=12, fontweight="bold")
    # plt.ylabel("Accuracy (Across-subject Mean Best Trial Acc, %)", fontsize=12, fontweight="bold")
    # 替换成极度专业、防杠的学术用语：
    plt.ylabel("Mean Subject-Dependent Accuracy (%)", fontsize=12, fontweight="bold")
    plt.title(f"Pareto Frontier: {args.label.capitalize()} (train_topk={args.train_topk}, mode={args.mode})",
              fontsize=13, fontweight="bold")

    # style
    plt.grid(True, alpha=0.25)
    plt.tight_layout()

    # legend
    plt.legend(frameon=True, fontsize=10)

    # save vector
    plt.savefig(args.out_prefix + ".pdf")
    plt.savefig(args.out_prefix + ".svg")
    plt.savefig(args.out_prefix + ".png", dpi=300)

    print("Saved:")
    print(" -", args.out_prefix + ".pdf")
    print(" -", args.out_prefix + ".svg")
    print(" -", args.out_prefix + ".png")

    print("\nFrontier points (lower x better, higher y better):")
    for i in frontier_idx:
        print(f"  keep_rate={keep_rates[i]:.2f} | relSOPs={rels[i]:.4f} | acc={means[i]:.2f}%")


if __name__ == "__main__":
    main()