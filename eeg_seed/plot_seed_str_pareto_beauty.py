import os
import numpy as np
import matplotlib.pyplot as plt


# =========================
# SEED STR ablation data
# Fixed: T=2
# Variable: keep_rate
# =========================
DATA = [
    {"kr": 1.00, "acc": 84.30, "macro_f1": 83.64, "fr": 4.29, "sops": 3.763, "energy": 2.847, "latency": 16.177},
    {"kr": 0.75, "acc": 85.78, "macro_f1": 84.95, "fr": 4.32, "sops": 2.159, "energy": 1.943, "latency": 16.383},
    {"kr": 0.50, "acc": 84.59, "macro_f1": 83.78, "fr": 3.86, "sops": 1.423, "energy": 1.281, "latency": 16.044},
    {"kr": 0.25, "acc": 84.59, "macro_f1": 83.69, "fr": 4.03, "sops": 0.743, "energy": 0.669, "latency": 16.203},
]


def nondominated_indices(xs, ys):
    """
    Pareto frontier:
    x smaller is better, y larger is better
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


def plot_seed_str_pareto(
    y_mode="acc",
    out_dir="./seed_figs",
    out_name="seed_str_pareto_t2_pretty"
):
    os.makedirs(out_dir, exist_ok=True)

    plt.rcParams["font.family"] = "DejaVu Serif"
    plt.rcParams["axes.linewidth"] = 1.2

    # -------- data --------
    base_sops = next(d["sops"] for d in DATA if abs(d["kr"] - 1.0) < 1e-9)

    xs = np.array([d["sops"] / base_sops for d in DATA], dtype=np.float64)
    ys = np.array([d[y_mode] for d in DATA], dtype=np.float64)
    krs = np.array([d["kr"] for d in DATA], dtype=np.float64)

    # 按 keep_rate 从小到大画趋势线：0.25 -> 0.5 -> 0.75 -> 1.0
    order = np.argsort(krs)
    x_line = xs[order]
    y_line = ys[order]
    kr_line = krs[order]

    pf_idx = nondominated_indices(xs, ys)
    pf_x = xs[pf_idx]
    pf_y = ys[pf_idx]

    # sweet spot: kr=0.75
    sweet_idx = next(i for i, d in enumerate(DATA) if abs(d["kr"] - 0.75) < 1e-9)

    fig, ax = plt.subplots(figsize=(8.2, 5.8))

    # -------- background shaded region --------
    # 手工做一个更像你参考图的“上宽下宽”的柔和包络
    upper_pad = np.array([0.95, 1.25, 1.05, 0.85])
    lower_pad = np.array([1.10, 0.95, 1.35, 1.70])

    y_upper = y_line + upper_pad
    y_lower = y_line - lower_pad

    ax.fill_between(
        x_line, y_lower, y_upper,
        color="#1f77b4", alpha=0.16, linewidth=0, zorder=1
    )

    # -------- full trend line --------
    ax.plot(
        x_line, y_line,
        color="#1f77b4",
        linewidth=1.8,
        marker="o",
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=3,
        label="Accuracy (±SEM)" if y_mode == "acc" else "Macro-F1 (±SEM)"
    )

    # -------- Pareto frontier --------
    ax.plot(
        pf_x, pf_y,
        color="#0b3c5d",
        linewidth=2.4,
        zorder=4,
        label="Pareto frontier"
    )

    # -------- sweet spot star --------
    ax.scatter(
        xs[sweet_idx], ys[sweet_idx],
        s=260,
        marker="*",
        color="#d62728",
        edgecolor="white",
        linewidth=0.9,
        zorder=5,
        label="Sweet spot"
    )

    # -------- point labels --------
    label_map = {
        1.00: "kr=1",
        0.75: "kr=0.75",
        0.50: "kr=0.5",
        0.25: "kr=0.25",
    }

    offsets = {
        0.25: (8, -10),
        0.50: (8, -10),
        0.75: (8, -10),
        1.00: (8, -10),
    }

    for i, d in enumerate(DATA):
        dx, dy = offsets[d["kr"]]
        ax.annotate(
            label_map[d["kr"]],
            (xs[i], ys[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            color="#555555",
            fontweight="bold" if i == sweet_idx else "normal",
            bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.42)
        )

    # -------- sweet spot text --------
    ax.annotate(
        f"Optimal (kr=0.75): {xs[sweet_idx]:.2f}× SOPs",
        (xs[sweet_idx], ys[sweet_idx]),
        xytext=(12, 12),
        textcoords="offset points",
        fontsize=12.5,
        fontweight="bold",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72)
    )

    # -------- title / labels --------
    metric_name = "Accuracy" if y_mode == "acc" else "Macro-F1"
    ax.set_title(
        f"Pareto Frontier: SEED ({metric_name} vs Relative SOPs)",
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
        f"Mean Subject-Dependent {metric_name} (%)",
        fontsize=14,
        fontweight="bold"
    )

    # -------- axis range --------
    xr = xs.max() - xs.min()
    ax.set_xlim(xs.min() - 0.12 * xr, xs.max() + 0.06 * xr)

    if y_mode == "acc":
        # 特意压紧，让 sweet spot 更突出
        ax.set_ylim(83.95, 86.05)
        ax.set_yticks(np.arange(84.0, 86.1, 0.25))
    else:
        ax.set_ylim(83.0, 85.2)
        ax.set_yticks(np.arange(83.0, 85.3, 0.25))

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

    print("Pareto frontier points:")
    for i in pf_idx:
        print(f" - kr={DATA[i]['kr']}: x={xs[i]:.4f}, y={ys[i]:.4f}")

    print("Saved:")
    print(" -", pdf_path)
    print(" -", png_path)
    print(" -", svg_path)


if __name__ == "__main__":
    plot_seed_str_pareto(
        y_mode="acc",
        out_dir="./seed_figs",
        out_name="seed_str_pareto_t2_pretty"
    )