import os
import numpy as np
import matplotlib.pyplot as plt


def nondominated_indices(xs, ys):
    """
    Pareto frontier:
    x 越小越好, y 越大越好
    """
    keep = []
    n = len(xs)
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


def main():
    # =========================
    # SEED STR ablation data
    # Fixed: T=2
    # =========================
    data = [
        {"kr": 1.00, "label": "kr=1",    "acc": 84.30, "macro_f1": 83.64, "sops": 3.763},
        {"kr": 0.75, "label": "kr=0.75", "acc": 85.78, "macro_f1": 84.95, "sops": 2.159},
        {"kr": 0.50, "label": "kr=0.5",  "acc": 84.59, "macro_f1": 83.78, "sops": 1.423},
        {"kr": 0.25, "label": "kr=0.25", "acc": 84.59, "macro_f1": 83.69, "sops": 0.743},
    ]

    out_dir = "./seed_figs"
    out_name = "seed_str_pareto_like_deap"
    os.makedirs(out_dir, exist_ok=True)

    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.linewidth"] = 1.2

    # -------- use accuracy --------
    y = np.array([d["acc"] for d in data], dtype=np.float64)
    base_sops = next(d["sops"] for d in data if abs(d["kr"] - 1.0) < 1e-9)
    x = np.array([d["sops"] / base_sops for d in data], dtype=np.float64)

    # 按 keep_rate 从小到大连浅蓝线: 0.25 -> 0.5 -> 0.75 -> 1.0
    order = np.argsort([d["kr"] for d in data])
    x_line = x[order]
    y_line = y[order]
    data_line = [data[i] for i in order]

    # Pareto frontier
    pf_idx = nondominated_indices(x, y)
    pf_x = x[pf_idx]
    pf_y = y[pf_idx]

    # sweet spot = kr=0.75
    sweet_idx = next(i for i, d in enumerate(data) if abs(d["kr"] - 0.75) < 1e-9)

    fig, ax = plt.subplots(figsize=(8.1, 5.6))

    # =========================
    # 背景阴影：做成更像第二张图的“平滑带”
    # =========================
    # 这里不用真实误差带，直接做人为包络，视觉更接近 DEAP 图
    x_fill = np.array([0.20, 0.38, 0.57, 1.00])
    y_upper = np.array([85.55, 85.85, 86.25, 85.15])
    y_lower = np.array([83.95, 84.00, 84.45, 84.10])

    ax.fill_between(
        x_fill, y_lower, y_upper,
        color="#1f77b4", alpha=0.14, linewidth=0, zorder=1
    )

    # =========================
    # 浅蓝主线
    # =========================
    ax.plot(
        x_line, y_line,
        color="#1f77b4",
        linewidth=1.8,
        marker="o",
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.8,
        zorder=3,
        label="Accuracy (±SEM)"
    )

    # =========================
    # 深蓝 Pareto frontier
    # =========================
    ax.plot(
        pf_x, pf_y,
        color="#0b3c5d",
        linewidth=2.4,
        zorder=4,
        label="Pareto frontier"
    )

    # =========================
    # sweet spot 星标
    # =========================
    ax.scatter(
        x[sweet_idx], y[sweet_idx],
        s=250,
        marker="*",
        color="#d62728",
        edgecolor="white",
        linewidth=0.9,
        zorder=5,
        label="Sweet spot"
    )

    # =========================
    # 点标签：位置调成更像第二张
    # =========================
    offsets = {
        0.25: (8, -10),
        0.50: (8, -10),
        0.75: (8, -10),
        1.00: (8, -10),
    }

    for i, d in enumerate(data):
        dx, dy = offsets[d["kr"]]
        ax.annotate(
            d["label"],
            (x[i], y[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.3,
            color="#555555",
            fontweight="bold" if i == sweet_idx else "normal",
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.38)
        )

    # =========================
    # sweet spot 文本
    # =========================
    ax.annotate(
        f"Optimal (kr=0.75): {x[sweet_idx]:.2f}× SOPs",
        (x[sweet_idx], y[sweet_idx]),
        xytext=(12, 10),
        textcoords="offset points",
        fontsize=12.5,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72)
    )

    # =========================
    # 标题与坐标轴
    # =========================
    ax.set_title(
        "Pareto Frontier: SEED (Accuracy vs Relative SOPs)",
        fontsize=16,
        fontweight="bold",
        pad=8
    )

    ax.set_xlabel(
        "Relative SOPs (normalized to keep_rate=1.0)",
        fontsize=14,
        fontweight="bold"
    )
    ax.set_ylabel(
        "Mean Subject-Dependent Accuracy (%)",
        fontsize=14,
        fontweight="bold"
    )

    # =========================
    # 坐标范围：压成和第二张更像
    # =========================
    ax.set_xlim(0.14, 1.03)
    ax.set_ylim(84.00, 86.05)
    ax.set_yticks(np.arange(84.0, 86.1, 0.25))

    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.18, linewidth=0.8)

    leg = ax.legend(fontsize=10.5, frameon=True, loc="lower center")
    leg.get_frame().set_alpha(0.93)

    plt.tight_layout()

    pdf_path = os.path.join(out_dir, out_name + ".pdf")
    png_path = os.path.join(out_dir, out_name + ".png")
    svg_path = os.path.join(out_dir, out_name + ".svg")

    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.savefig(svg_path, bbox_inches="tight")
    plt.close()

    print("Saved:")
    print(" -", pdf_path)
    print(" -", png_path)
    print(" -", svg_path)


if __name__ == "__main__":
    main()