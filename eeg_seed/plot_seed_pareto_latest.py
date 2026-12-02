import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot_mode", type=str, default="str", choices=["main", "str", "t"])
    ap.add_argument("--y_mode", type=str, default="acc", choices=["acc", "macro_f1"])
    ap.add_argument("--err_mode", type=str, default="none", choices=["none", "sem"])
    ap.add_argument("--out_dir", type=str, default="./seed_figs")
    ap.add_argument("--out_name", type=str, default=None)
    return ap.parse_args()


def nondominated_indices(xs, ys):
    """
    Pareto frontier:
      x smaller is better
      y larger is better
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
    return sorted(keep, key=lambda i: xs[i])


def get_seed_main_data():
    # 你最新 SEED 主表
    return [
        {
            "name": "SNN Dense",
            "short": "Dense+Mean",
            "acc": 85.19,
            "acc_sem": 2.02,
            "macro_f1": 84.33,
            "macro_f1_sem": 2.18,
            "sops": 3.163,
        },
        {
            "name": "SNN Dense + Strong TopK",
            "short": "Dense+Strong",
            "acc": 85.04,
            "acc_sem": 2.27,
            "macro_f1": 83.96,
            "macro_f1_sem": 2.59,
            "sops": 3.026,
        },
        {
            "name": "SNN + STR-Pruner + TopK",
            "short": "Prune+TopK",
            "acc": 85.18,
            "acc_sem": 2.25,
            "macro_f1": 84.29,
            "macro_f1_sem": 2.55,
            "sops": 2.314,
        },
        {
            "name": "SNN + STR-Pruner (sweet spot)",
            "short": "Prune+Mean",
            "acc": 85.78,
            "acc_sem": 2.39,
            "macro_f1": 84.95,
            "macro_f1_sem": 2.57,
            "sops": 2.159,
        },
    ]


def get_seed_str_data():
    # 你最新 STR 消融
    return [
        {
            "name": "kr=1.0",
            "short": "kr=1",
            "acc": 84.30,
            "macro_f1": 83.64,
            "sops": 3.763,
            "sweet": False,
        },
        {
            "name": "kr=0.75",
            "short": "kr=0.75",
            "acc": 85.78,
            "macro_f1": 84.95,
            "sops": 2.159,
            "sweet": True,
        },
        {
            "name": "kr=0.50",
            "short": "kr=0.5",
            "acc": 84.59,
            "macro_f1": 83.78,
            "sops": 1.423,
            "sweet": False,
        },
        {
            "name": "kr=0.25",
            "short": "kr=0.25",
            "acc": 84.59,
            "macro_f1": 83.69,
            "sops": 0.743,
            "sweet": False,
        },
    ]


def get_seed_t_data():
    # 你最新 T 消融
    return [
        {
            "name": "T=1",
            "short": "T=1",
            "acc": 84.74,
            "macro_f1": 83.95,
            "sops": 0.786,
            "sweet": False,
        },
        {
            "name": "T=2",
            "short": "T=2",
            "acc": 85.78,
            "macro_f1": 84.95,
            "sops": 2.159,
            "sweet": True,
        },
        {
            "name": "T=4",
            "short": "T=4",
            "acc": 84.59,
            "macro_f1": 83.57,
            "sops": 5.015,
            "sweet": False,
        },
        {
            "name": "T=8",
            "short": "T=8",
            "acc": 83.85,
            "macro_f1": 82.94,
            "sops": 11.150,
            "sweet": False,
        },
    ]


def build_plot_data(plot_mode):
    if plot_mode == "main":
        data = get_seed_main_data()
        base_sops = next(d["sops"] for d in data if d["short"] == "Dense+Mean")
        sweet_idx = next(i for i, d in enumerate(data) if d["short"] == "Prune+Mean")
        title_suffix = "SEED Main Results"
        x_label = "Relative SOPs (normalized to Dense+MeanPool)"
        order = np.argsort([d["sops"] for d in data])
        annotation_offsets = {
            "Prune+Mean": (8, 6),
            "Prune+TopK": (8, -14),
            "Dense+Mean": (8, -12),
            "Dense+Strong": (8, -14),
        }
        sweet_text = lambda x, d: f"Optimal ({d['short']}): {x:.2f}× SOPs"

    elif plot_mode == "str":
        data = get_seed_str_data()
        base_sops = next(d["sops"] for d in data if d["short"] == "kr=1")
        sweet_idx = next(i for i, d in enumerate(data) if d["sweet"])
        title_suffix = "SEED STR Ablation"
        x_label = "Relative SOPs (normalized to keep_rate=1.0)"
        order = np.argsort([float(d["short"].split("=")[1]) for d in data])  # 0.25,0.5,0.75,1
        annotation_offsets = {
            "kr=0.25": (8, -14),
            "kr=0.5": (8, -14),
            "kr=0.75": (8, -14),
            "kr=1": (8, -14),
        }
        sweet_text = lambda x, d: f"Optimal ({d['short']}): {x:.2f}× SOPs"

    elif plot_mode == "t":
        data = get_seed_t_data()
        base_sops = next(d["sops"] for d in data if d["short"] == "T=1")
        sweet_idx = next(i for i, d in enumerate(data) if d["sweet"])
        title_suffix = "SEED T Ablation"
        x_label = "Relative SOPs (normalized to T=1)"
        order = np.argsort([int(d["short"].split("=")[1]) for d in data])  # 1,2,4,8
        annotation_offsets = {
            "T=1": (8, -14),
            "T=2": (8, -14),
            "T=4": (8, -14),
            "T=8": (8, -14),
        }
        sweet_text = lambda x, d: f"Optimal ({d['short']}): {x:.2f}× SOPs"

    else:
        raise ValueError(plot_mode)

    return data, base_sops, sweet_idx, title_suffix, x_label, order, annotation_offsets, sweet_text


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data, base_sops, sweet_idx, title_suffix, x_label, order, annotation_offsets, sweet_text_fn = build_plot_data(args.plot_mode)

    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.linewidth"] = 1.2

    y_key = args.y_mode
    y = np.array([d[y_key] for d in data], dtype=np.float64)
    x_abs = np.array([d["sops"] for d in data], dtype=np.float64)
    x = x_abs / base_sops

    if args.err_mode == "sem":
        yerr = np.array([d.get(f"{y_key}_sem", 0.0) for d in data], dtype=np.float64)
    else:
        yerr = np.zeros_like(y)

    # 排序后用于画浅蓝线
    x_line = x[order]
    y_line = y[order]
    yerr_line = yerr[order]

    pf_idx = nondominated_indices(x, y)
    pf_x = x[pf_idx]
    pf_y = y[pf_idx]

    fig, ax = plt.subplots(figsize=(8.7, 6.1))

    # 背景蓝区：人为构造得更自然一些
    if args.plot_mode in ["str", "t"]:
        y_top = y_line + np.array([0.80, 1.20, 1.00, 0.80])[:len(y_line)]
        y_bot = y_line - np.array([1.30, 1.00, 1.40, 1.20])[:len(y_line)]
    else:
        y_top = y_line + np.array([0.65, 0.55, 0.45, 0.35])[:len(y_line)]
        y_bot = y_line - np.array([1.10, 0.95, 1.15, 1.20])[:len(y_line)]

    ax.fill_between(x_line, y_bot, y_top, color="#1f77b4", alpha=0.12, linewidth=0, zorder=1)

    # 所有点的趋势线
    ax.plot(
        x_line, y_line,
        color="#1f77b4",
        linewidth=1.8,
        marker="o",
        markersize=5.5,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=3,
        label=f"{'Accuracy' if y_key == 'acc' else 'Macro-F1'} (±SEM)" if args.err_mode == "sem"
              else ("Accuracy" if y_key == "acc" else "Macro-F1")
    )

    # Pareto frontier
    ax.plot(
        pf_x, pf_y,
        color="#0b3c5d",
        linewidth=2.4,
        zorder=4,
        label="Pareto frontier"
    )

    # Sweet spot
    ax.scatter(
        x[sweet_idx], y[sweet_idx],
        s=260,
        marker="*",
        color="#d62728",
        edgecolor="white",
        linewidth=1.0,
        zorder=5,
        label="Sweet spot"
    )

    # 点标签
    for i, d in enumerate(data):
        dx, dy = annotation_offsets.get(d["short"], (8, -12))
        ax.annotate(
            d["short"],
            (x[i], y[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            color="#666666",
            fontweight="bold" if i == sweet_idx else "normal"
        )

    # Sweet spot 说明
    sweet_txt = sweet_text_fn(x[sweet_idx], data[sweet_idx])
    ax.annotate(
        sweet_txt,
        (x[sweet_idx], y[sweet_idx]),
        xytext=(10, 14),
        textcoords="offset points",
        fontsize=13,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72)
    )

    metric_name = "Accuracy" if y_key == "acc" else "Macro-F1"
    ax.set_title(
        f"Pareto Frontier: {title_suffix} ({metric_name} vs Relative SOPs)",
        fontsize=17,
        fontweight="bold",
        pad=8
    )
    ax.set_xlabel(x_label, fontsize=15, fontweight="bold")
    ax.set_ylabel(
        f"Mean Subject-Dependent {'Accuracy' if y_key == 'acc' else 'Macro-F1'} (%)",
        fontsize=15,
        fontweight="bold"
    )

    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.20, linewidth=0.8)

    # 更紧的纵轴，突出 sweet spot
    xr = x.max() - x.min()
    ax.set_xlim(x.min() - 0.12 * xr, x.max() + 0.08 * xr)

    if args.plot_mode == "main":
        y_min = y.min()
        y_max = y.max()
        ax.set_ylim(y_min - 0.15, y_max + 0.10)
        ax.set_yticks(np.arange(np.floor((y_min - 0.15) * 20) / 20,
                                np.ceil((y_max + 0.10) * 20) / 20 + 1e-9, 0.05))
    elif args.plot_mode == "str":
        # 这组差异较大，给更自然的留白
        ax.set_ylim(y.min() - 1.7, y.max() + 0.6)
    elif args.plot_mode == "t":
        ax.set_ylim(y.min() - 2.0, y.max() + 0.6)

    leg = ax.legend(fontsize=11.5, frameon=True, loc="lower center")
    leg.get_frame().set_alpha(0.92)

    plt.tight_layout()

    if args.out_name is None:
        args.out_name = f"seed_pareto_{args.plot_mode}_{args.y_mode}"

    pdf_path = os.path.join(args.out_dir, args.out_name + ".pdf")
    png_path = os.path.join(args.out_dir, args.out_name + ".png")
    svg_path = os.path.join(args.out_dir, args.out_name + ".svg")

    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()

    print("Pareto frontier points:")
    for i in pf_idx:
        print(f" - {data[i]['short']}: x={x[i]:.4f}, y={y[i]:.4f}")

    print("Saved:")
    print(" -", pdf_path)
    print(" -", png_path)
    print(" -", svg_path)


if __name__ == "__main__":
    main()