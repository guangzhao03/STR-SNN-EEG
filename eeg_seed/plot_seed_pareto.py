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
    ap.add_argument("--out_name", type=str, default="seed_pareto_like_valence_fixed")
    ap.add_argument("--sweet_name", type=str, default="Light Pruning + MeanPool")
    return ap.parse_args()


def get_seed_data():
    # 你当前整理好的 SEED 结果
    n_sub = 15
    return [
        {
            "name": "Dense + MeanPool",
            "short": "Dense+Mean",
            "keep_rate": 1.0,
            "eval_topk": 1.0,
            "acc": 84.59,
            "acc_err_std": 9.95,
            "acc_err_sem": 9.95 / np.sqrt(n_sub),
            "macro_f1": 83.51,
            "macro_f1_err_std": 11.07,
            "macro_f1_err_sem": 11.07 / np.sqrt(n_sub),
            "sops": 35.826,   # K
        },
        {
            "name": "Dense + TopK",
            "short": "Dense+TopK",
            "keep_rate": 1.0,
            "eval_topk": 0.5,
            "acc": 84.74,
            "acc_err_std": 7.95,
            "acc_err_sem": 7.95 / np.sqrt(n_sub),
            "macro_f1": 84.08,
            "macro_f1_err_std": 8.32,
            "macro_f1_err_sem": 8.32 / np.sqrt(n_sub),
            "sops": 36.580,
        },
        {
            "name": "Dense + Strong TopK",
            "short": "Dense+Strong",
            "keep_rate": 1.0,
            "eval_topk": 0.25,
            "acc": 84.44,
            "acc_err_std": 8.16,
            "acc_err_sem": 8.16 / np.sqrt(n_sub),
            "macro_f1": 83.76,
            "macro_f1_err_std": 8.83,
            "macro_f1_err_sem": 8.83 / np.sqrt(n_sub),
            "sops": 37.733,
        },
        {
            "name": "Light Pruning + MeanPool",
            "short": "Prune+Mean",
            "keep_rate": 0.75,
            "eval_topk": 1.0,
            "acc": 84.59,
            "acc_err_std": 10.02,
            "acc_err_sem": 10.02 / np.sqrt(n_sub),
            "macro_f1": 83.63,
            "macro_f1_err_std": 11.14,
            "macro_f1_err_sem": 11.14 / np.sqrt(n_sub),
            "sops": 25.675,
        },
        {
            "name": "Light Pruning + TopK",
            "short": "Prune+TopK",
            "keep_rate": 0.75,
            "eval_topk": 0.5,
            "acc": 83.41,
            "acc_err_std": 9.87,
            "acc_err_sem": 9.87 / np.sqrt(n_sub),
            "macro_f1": 82.28,
            "macro_f1_err_std": 10.49,
            "macro_f1_err_sem": 10.49 / np.sqrt(n_sub),
            "sops": 25.271,
        },
        {
            "name": "Light Pruning + Strong TopK",
            "short": "Prune+Strong",
            "keep_rate": 0.75,
            "eval_topk": 0.25,
            "acc": 83.26,
            "acc_err_std": 10.42,
            "acc_err_sem": 10.42 / np.sqrt(n_sub),
            "macro_f1": 82.13,
            "macro_f1_err_std": 11.40,
            "macro_f1_err_sem": 11.40 / np.sqrt(n_sub),
            "sops": 25.688,
        },
    ]


def nondominated_indices(xs, ys):
    """
    Pareto frontier: x 越小越好, y 越大越好
    """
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

    base_sops = next(d["sops"] for d in data if d["name"] == "Dense + MeanPool")
    x = x_abs / base_sops if args.normalize_x else x_abs

    # Pareto frontier
    pf_idx = nondominated_indices(x, y)
    pf_x = x[pf_idx]
    pf_y = y[pf_idx]

    # sweet spot
    sweet_idx = next((i for i, d in enumerate(data) if d["name"] == args.sweet_name), None)
    if sweet_idx is None:
        sweet_idx = pf_idx[0]

    # 排序后只用于阴影带
    sort_idx = np.argsort(x)
    xs = x[sort_idx]
    ys = y[sort_idx]
    yerrs = yerr[sort_idx]

    fig, ax = plt.subplots(figsize=(11.5, 8.0))

    # 1) 更淡的误差阴影带
    ax.fill_between(xs, ys - yerrs, ys + yerrs, color="#1f77b4", alpha=0.10, linewidth=0)

    # 2) 所有点只画散点，不连浅蓝线
    ax.scatter(
        x, y,
        s=75,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.9,
        zorder=4,
        label=f"{'Accuracy' if y_key == 'acc' else 'Macro-F1'} (±{args.err.upper()})"
    )

    # 3) Pareto frontier 单独粗线
    ax.plot(
        pf_x, pf_y,
        linewidth=4.0,
        color="#0b3c5d",
        marker="o",
        markersize=8,
        zorder=5,
        label="Pareto frontier"
    )

    # 4) sweet spot
    ax.scatter(
        x[sweet_idx], y[sweet_idx],
        s=700, marker="*",
        color="#d62728", edgecolor="white", linewidth=1.6,
        zorder=6, label="Sweet spot"
    )

    # 5) 只给 Pareto 点标注
    offsets = {
        "Dense+TopK": (8, 8),
        "Prune+Mean": (8, 8),
        "Prune+TopK": (8, -18),
    }

    for i in pf_idx:
        d = data[i]
        dx, dy = offsets.get(d["short"], (6, 6))
        ax.annotate(
            d["short"],
            (x[i], y[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=13,
            fontweight="bold",
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.55)
        )

    # 6) 可选：给非 Pareto 点更小、更淡的文字
    non_pf = [i for i in range(len(data)) if i not in pf_idx]
    small_offsets = {
        "Dense+Mean": (6, -16),
        "Dense+Strong": (6, -16),
        "Prune+Strong": (6, -16),
    }
    for i in non_pf:
        d = data[i]
        dx, dy = small_offsets.get(d["short"], (4, -12))
        ax.annotate(
            d["short"],
            (x[i], y[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
            color="#666666"
        )

    # 7) sweet spot 大字说明
    if args.normalize_x:
        sweet_txt = f"Optimal ({data[sweet_idx]['short']}): {x[sweet_idx]:.2f}× SOPs"
        x_label = "Relative SOPs (normalized to Dense+MeanPool)"
    else:
        sweet_txt = f"Optimal ({data[sweet_idx]['short']}): {x_abs[sweet_idx]:.2f} K SOPs"
        x_label = "SOPs (K) per inference"

    ax.annotate(
        sweet_txt,
        (x[sweet_idx], y[sweet_idx]),
        xytext=(22, 28),
        textcoords="offset points",
        fontsize=20,
        fontweight="bold",
        color="#2f2f2f",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72)
    )

    title_y = "Accuracy" if y_key == "acc" else "Macro-F1"
    ax.set_title(
        f"Pareto Frontier: SEED ({title_y} vs {'Relative SOPs' if args.normalize_x else 'SOPs'})",
        fontsize=24,
        fontweight="bold",
        pad=10
    )

    ax.set_xlabel(x_label, fontsize=22, fontweight="bold")
    ax.set_ylabel(
        f"Within-Subject Mean {'Accuracy' if y_key == 'acc' else 'Macro-F1'} (%)",
        fontsize=22,
        fontweight="bold"
    )

    ax.tick_params(axis="both", labelsize=17)
    ax.grid(True, alpha=0.25, linewidth=1.2)

    # 8) 横纵轴范围更松一些
    xr = x.max() - x.min()
    yr = y.max() - y.min()
    ax.set_xlim(x.min() - 0.15 * xr, x.max() + 0.15 * xr)
    ax.set_ylim(y.min() - 0.18 * yr, y.max() + 0.12 * yr)

    leg = ax.legend(fontsize=17, frameon=True, loc="lower center")
    leg.get_frame().set_alpha(0.92)

    plt.tight_layout()

    pdf_path = os.path.join(args.out_dir, args.out_name + ".pdf")
    svg_path = os.path.join(args.out_dir, args.out_name + ".svg")
    png_path = os.path.join(args.out_dir, args.out_name + ".png")

    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Pareto frontier points:")
    for i in pf_idx:
        print(f" - {data[i]['name']}: x={x[i]:.4f}, y={y[i]:.4f}")

    print("Saved:")
    print(" -", pdf_path)
    print(" -", svg_path)
    print(" -", png_path)


if __name__ == "__main__":
    main()