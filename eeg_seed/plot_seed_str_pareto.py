import os
import argparse
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--y_mode", type=str, default="acc", choices=["acc", "macro_f1"])
    ap.add_argument("--err", type=str, default="sem", choices=["std", "sem"])
    ap.add_argument("--out_dir", type=str, default="./seed_figs")
    ap.add_argument("--out_name", type=str, default="seed_str_pareto_t2_eval0p5")
    ap.add_argument("--sweet_kr", type=float, default=0.5)
    return ap.parse_args()


def get_seed_str_ablation_data():
    """
    固定:
      - T = 2
      - eval_topk_ratio = 0.50
    变化:
      - keep_rate = 1.0 / 0.75 / 0.5 / 0.25
    """
    return [
        {
            "kr": 1.00,
            "label": "kr=1",
            "acc": 84.30,
            "acc_err_std": 9.48,
            "acc_err_sem": 2.45,
            "macro_f1": 83.64,
            "macro_f1_err_std": 10.22,
            "macro_f1_err_sem": 2.64,
            "fr": 4.29,
            "fr_err_std": 0.2415,
            "fr_err_sem": 0.0623,
            "sops": 3.163,  # M
            "latency": 16.177,
            "latency_std": 0.785,
        },
        {
            "kr": 0.75,
            "label": "kr=0.75",
            "acc": 84.44,
            "acc_err_std": 10.36,
            "acc_err_sem": 2.67,
            "macro_f1": 83.54,
            "macro_f1_err_std": 10.48,
            "macro_f1_err_sem": 2.71,
            "fr": 4.00,
            "fr_err_std": 0.1925,
            "fr_err_sem": 0.0497,
            "sops": 2.214,  # M
            "latency": 16.383,
            "latency_std": 0.636,
        },
        {
            "kr": 0.50,
            "label": "kr=0.5",
            "acc": 84.59,
            "acc_err_std": 7.86,
            "acc_err_sem": 2.03,
            "macro_f1": 83.78,
            "macro_f1_err_std": 8.48,
            "macro_f1_err_sem": 2.19,
            "fr": 3.86,
            "fr_err_std": 0.3448,
            "fr_err_sem": 0.0890,
            "sops": 1.423,  # M
            "latency": 16.044,
            "latency_std": 0.565,
        },
        {
            "kr": 0.25,
            "label": "kr=0.25",
            "acc": 84.59,
            "acc_err_std": 8.21,
            "acc_err_sem": 2.12,
            "macro_f1": 83.69,
            "macro_f1_err_std": 9.07,
            "macro_f1_err_sem": 2.34,
            "fr": 4.03,
            "fr_err_std": 0.2904,
            "fr_err_sem": 0.0750,
            "sops": 0.743,  # M
            "latency": 16.203,
            "latency_std": 0.487,
        },
    ]


def nondominated_indices(xs, ys):
    """
    Pareto frontier:
      - x 越小越好
      - y 越大越好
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

    data = get_seed_str_ablation_data()

    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.linewidth"] = 1.2

    y_key = args.y_mode
    y_err_key = f"{y_key}_err_{args.err}"

    y = np.array([d[y_key] for d in data], dtype=np.float64)
    yerr = np.array([d[y_err_key] for d in data], dtype=np.float64)

    base_sops = next(d["sops"] for d in data if abs(d["kr"] - 1.0) < 1e-8)
    x_abs = np.array([d["sops"] for d in data], dtype=np.float64)
    x = x_abs / base_sops

    # 为了和 DEAP 图风格一致，按 kr 顺序排点：0.25 -> 0.5 -> 0.75 -> 1.0
    order = np.argsort([d["kr"] for d in data])
    x_line = x[order]
    y_line = y[order]
    yerr_line = yerr[order]
    data_line = [data[i] for i in order]

    pf_idx = nondominated_indices(x, y)
    pf_x = x[pf_idx]
    pf_y = y[pf_idx]

    sweet_idx = next((i for i, d in enumerate(data) if abs(d["kr"] - args.sweet_kr) < 1e-8), None)
    if sweet_idx is None:
        sweet_idx = pf_idx[0]

    fig, ax = plt.subplots(figsize=(8.6, 6.2))

    # 更像 DEAP 图的“平滑背景蓝区”：手工包络，而不是严格误差带
    x_fill = x_line
    y_top = y_line + np.array([0.22, 0.20, 0.17, 0.15])
    y_bot = y_line - np.array([1.10, 1.00, 1.15, 1.20])
    ax.fill_between(x_fill, y_bot, y_top, color="#1f77b4", alpha=0.14, linewidth=0, zorder=1)

    # 所有点的浅蓝趋势线
    ax.plot(
        x_line, y_line,
        color="#1f77b4",
        linewidth=2.0,
        marker="o",
        markersize=6.5,
        markeredgecolor="white",
        markeredgewidth=0.9,
        zorder=3,
        label=f"{'Accuracy' if y_key == 'acc' else 'Macro-F1'} (±{args.err.upper()})"
    )

    # Pareto frontier 深蓝粗线
    ax.plot(
        pf_x, pf_y,
        color="#0b3c5d",
        linewidth=3.0,
        marker="o",
        markersize=0,
        zorder=4,
        label="Pareto frontier"
    )

    # Sweet spot
    ax.scatter(
        x[sweet_idx], y[sweet_idx],
        s=320,
        marker="*",
        color="#d62728",
        edgecolor="white",
        linewidth=1.2,
        zorder=5,
        label="Sweet spot"
    )

    # 点标签
    offsets = {
        0.25: (8, -14),
        0.50: (8, -14),
        0.75: (8, -14),
        1.00: (8, -14),
    }
    for i, d in enumerate(data):
        dx, dy = offsets.get(d["kr"], (6, -12))
        ax.annotate(
            d["label"],
            (x[i], y[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=10,
            color="#555555",
            fontweight="bold" if abs(d["kr"] - args.sweet_kr) < 1e-8 else "normal",
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.45)
        )

    # sweet spot 大字说明
    sweet_txt = f"Optimal (kr={data[sweet_idx]['kr']}): {x[sweet_idx]:.2f}× SOPs"
    ax.annotate(
        sweet_txt,
        (x[sweet_idx], y[sweet_idx]),
        xytext=(14, 12),
        textcoords="offset points",
        fontsize=15,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.75)
    )

    # 标题
    metric_name = "Accuracy" if y_key == "acc" else "Macro-F1"
    ax.set_title(
        f"Pareto Frontier: SEED ({metric_name} vs Relative SOPs)",
        fontsize=18,
        fontweight="bold",
        pad=8
    )

    ax.set_xlabel(
        "Relative SOPs (normalized to keep_rate=1.0)",
        fontsize=16,
        fontweight="bold"
    )
    ax.set_ylabel(
        f"Mean Subject-Dependent {'Accuracy' if y_key == 'acc' else 'Macro-F1'} (%)",
        fontsize=16,
        fontweight="bold"
    )

    ax.tick_params(axis="both", labelsize=12)
    ax.grid(True, alpha=0.22, linewidth=0.8)

    # 范围调得更像你 DEAP 图
    xr = x.max() - x.min()
    yr = y.max() - y.min()
    ax.set_xlim(x.min() - 0.15 * xr, x.max() + 0.10 * xr)
    ax.set_ylim(y.min() - 1.6, y.max() + 0.35)

    leg = ax.legend(fontsize=12, frameon=True, loc="lower center")
    leg.get_frame().set_alpha(0.92)

    plt.tight_layout()

    pdf_path = os.path.join(args.out_dir, args.out_name + ".pdf")
    png_path = os.path.join(args.out_dir, args.out_name + ".png")
    svg_path = os.path.join(args.out_dir, args.out_name + ".svg")

    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()

    print("Pareto frontier points:")
    for i in pf_idx:
        print(f" - {data[i]['label']}: x={x[i]:.4f}, y={y[i]:.4f}")

    print("Saved:")
    print(" -", pdf_path)
    print(" -", png_path)
    print(" -", svg_path)


if __name__ == "__main__":
    main()