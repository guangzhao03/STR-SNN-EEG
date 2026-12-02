import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--y_mode", type=str, default="acc", choices=["acc", "macro_f1"])
    ap.add_argument("--err", type=str, default="sem", choices=["std", "sem"])
    ap.add_argument("--normalize_x", action="store_true",
                    help="use relative SOPs normalized to Dense+MeanPool")
    ap.add_argument("--out_dir", type=str, default="./seed_figs")
    ap.add_argument("--out_name", type=str, default="seed_pareto_main_new_connected")
    ap.add_argument("--sweet_name", type=str,
                    default="SNN + STR-Pruner (★sweet spot)")
    return ap.parse_args()


def get_seed_data():
    n_sub = 15
    return [
        {
            "name": "SNN Dense",
            "plot_name": "Dense+Mean",
            "acc": 85.19,
            "acc_err_std": 7.82,
            "acc_err_sem": 7.82 / np.sqrt(n_sub),
            "macro_f1": 84.33,
            "macro_f1_err_std": 8.46,
            "macro_f1_err_sem": 8.46 / np.sqrt(n_sub),
            "sops": 7.228,  # M
        },
        {
            "name": "SNN Dense + Strong TopK",
            "plot_name": "Dense+Strong",
            "acc": 85.04,
            "acc_err_std": 8.79,
            "acc_err_sem": 8.79 / np.sqrt(n_sub),
            "macro_f1": 83.96,
            "macro_f1_err_std": 10.02,
            "macro_f1_err_sem": 10.02 / np.sqrt(n_sub),
            "sops": 7.494,  # M
        },
        {
            "name": "SNN + STR-Pruner",
            "plot_name": "Prune+TopK",
            "acc": 85.18,
            "acc_err_std": 8.72,
            "acc_err_sem": 8.72 / np.sqrt(n_sub),
            "macro_f1": 84.29,
            "macro_f1_err_std": 9.87,
            "macro_f1_err_sem": 9.87 / np.sqrt(n_sub),
            "sops": 4.783,  # M
        },
        {
            "name": "SNN + STR-Pruner (★sweet spot)",
            "plot_name": "Prune+Mean",
            "acc": 85.78,
            "acc_err_std": 9.27,
            "acc_err_sem": 9.27 / np.sqrt(n_sub),
            "macro_f1": 84.95,
            "macro_f1_err_std": 9.95,
            "macro_f1_err_sem": 9.95 / np.sqrt(n_sub),
            "sops": 5.043,  # M
        },
    ]


def nondominated_indices(xs, ys):
    n = len(xs)
    keep = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if (xs[j] <= xs[i] and ys[j] >= ys[i]) and (xs[j] < xs[i] or ys[j] > ys[i]):
                dominated = True
                break
        if not dominated:
            keep.append(i)
    keep = sorted(keep, key=lambda i: xs[i])
    return keep


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data = get_seed_data()

    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.linewidth"] = 1.6

    y_key = args.y_mode
    y_err_key = f"{y_key}_err_{args.err}"

    y = np.array([d[y_key] for d in data], dtype=np.float64)
    yerr = np.array([d[y_err_key] for d in data], dtype=np.float64)
    x_abs = np.array([d["sops"] for d in data], dtype=np.float64)

    base_sops = next(d["sops"] for d in data if d["plot_name"] == "Dense+Mean")
    x = x_abs / base_sops if args.normalize_x else x_abs

    pf_idx = nondominated_indices(x, y)
    pf_x = x[pf_idx]
    pf_y = y[pf_idx]

    sweet_idx = next((i for i, d in enumerate(data) if d["name"] == args.sweet_name), None)
    if sweet_idx is None:
        sweet_idx = pf_idx[0]

    sort_idx = np.argsort(x)
    xs = x[sort_idx]
    ys = y[sort_idx]
    yerrs = yerr[sort_idx]

    fig, ax = plt.subplots(figsize=(11.5, 8.0))

    # 阴影带
    ax.fill_between(xs, ys - yerrs, ys + yerrs, color="#1f77b4", alpha=0.12, linewidth=0)

    # 所有点连线
    ax.plot(
        xs, ys,
        linewidth=2.3,
        color="#1f77b4",
        marker="o",
        markersize=5.5,
        alpha=0.95,
        zorder=3,
        label=f"{'Accuracy' if y_key == 'acc' else 'Macro-F1'} (±{args.err.upper()})"
    )

    # 所有散点
    ax.scatter(
        x, y,
        s=55,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.8,
        zorder=4
    )

    # Pareto frontier 粗线
    ax.plot(
        pf_x, pf_y,
        linewidth=3.8,
        color="#0b3c5d",
        marker="o",
        markersize=6.5,
        zorder=5,
        label="Pareto frontier"
    )

    # Sweet spot
    ax.scatter(
        x[sweet_idx], y[sweet_idx],
        s=360, marker="*",
        color="#d62728", edgecolor="white", linewidth=1.3,
        zorder=6, label="Sweet spot"
    )

    offsets = {
        "Prune+Mean": (6, 6),
        "Prune+TopK": (6, -16),
        "Dense+Mean": (6, -12),
        "Dense+Strong": (6, -14),
    }

    for i, d in enumerate(data):
        dx, dy = offsets.get(d["plot_name"], (6, 6))
        ax.annotate(
            d["plot_name"],
            (x[i], y[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10 if i not in pf_idx else 12,
            fontweight="bold" if i == sweet_idx else "normal",
            color="#666666" if i not in pf_idx else "#444444"
        )

    if args.normalize_x:
        sweet_txt = f"Optimal ({data[sweet_idx]['plot_name']}): {x[sweet_idx]:.2f}× SOPs"
        x_label = "Relative SOPs (normalized to Dense+MeanPool)"
    else:
        sweet_txt = f"Optimal ({data[sweet_idx]['plot_name']}): {x_abs[sweet_idx]:.3f} M SOPs"
        x_label = "SOPs (M) per inference"

    ax.annotate(
        sweet_txt,
        (x[sweet_idx], y[sweet_idx]),
        xytext=(18, 16),
        textcoords="offset points",
        fontsize=18,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.70)
    )

    title_y = "Accuracy" if y_key == "acc" else "Macro-F1"
    ax.set_title(
        f"Pareto Frontier: SEED ({title_y} vs {'Relative SOPs' if args.normalize_x else 'SOPs'})",
        fontsize=22,
        fontweight="bold",
        pad=8
    )

    ax.set_xlabel(x_label, fontsize=20, fontweight="bold")
    ax.set_ylabel(
        f"Within-Subject Mean {'Accuracy' if y_key == 'acc' else 'Macro-F1'} (%)",
        fontsize=20, fontweight="bold"
    )

    ax.tick_params(axis="both", labelsize=15)
    ax.grid(True, alpha=0.25, linewidth=1.1)

    xr = x.max() - x.min()
    yr = y.max() - y.min()
    ax.set_xlim(x.min() - 0.15 * xr, x.max() + 0.12 * xr)
    ax.set_ylim(y.min() - 0.25 * yr, y.max() + 0.10 * yr)

    leg = ax.legend(fontsize=15, frameon=True, loc="lower center")
    leg.get_frame().set_alpha(0.92)

    plt.tight_layout()

    pdf_path = os.path.join(args.out_dir, args.out_name + ".pdf")
    svg_path = os.path.join(args.out_dir, args.out_name + ".svg")
    png_path = os.path.join(args.out_dir, args.out_name + ".png")

    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:")
    print(" -", pdf_path)
    print(" -", svg_path)
    print(" -", png_path)


if __name__ == "__main__":
    main()