"""Ablation triple panel (表4微观/宏观 + 表5 LOSO) — Chinese journal unified style."""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from journal_plot_style import (
    ACC_BAR,
    BBOX,
    ECE_LINE,
    F1_BAR,
    L1_C,
    L2_C,
    L3_C,
    SOP_LINE,
    apply_axis_font,
    fp_text,
    save_figure,
    setup_journal_fonts,
)


def _panel_label(ax, text, fp):
    """Centered panel label under each subplot."""
    ax.text(
        0.5, -0.26, text,
        transform=ax.transAxes, ha="center", va="top",
        fontsize=11, fontweight="bold", fontproperties=fp, color="black",
    )


def plot_ablation_triplet(out_dir="./figures"):
    os.makedirs(out_dir, exist_ok=True)
    setup_journal_fonts()
    fp = fp_text()

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.35))
    w = 0.36
    perf_ylim = (81, 89)
    err_kw = {"elinewidth": 0.8, "ecolor": "#444"}

    # ---------- (a) 表4 微观 M1–M4 ----------
    ax = axes[0]
    tags = ["M1", "M2", "M3", "M4"]
    acc_a = np.array([85.20, 85.43, 85.14, 85.77])
    acc_a_sem = np.array([2.61, 2.45, 2.01, 2.39])
    f1_a = np.array([84.32, 84.52, 84.22, 84.84])
    f1_a_sem = np.array([2.06, 2.31, 2.41, 2.57])
    sops = np.array([2.263, 2.235, 2.194, 2.138])
    x = np.arange(len(tags))

    b1 = ax.bar(
        x - w / 2, acc_a, w, yerr=acc_a_sem, color=ACC_BAR, alpha=0.88,
        edgecolor="#222", linewidth=0.5, hatch="///", capsize=2.5,
        error_kw=err_kw, label="准确率", zorder=2,
    )
    b2 = ax.bar(
        x + w / 2, f1_a, w, yerr=f1_a_sem, color=F1_BAR, alpha=0.95,
        edgecolor="#222", linewidth=0.5, hatch="...", capsize=2.5,
        error_kw=err_kw, label="宏平均F1", zorder=2,
    )
    for i, (va, vf, sea, sef) in enumerate(zip(acc_a, f1_a, acc_a_sem, f1_a_sem)):
        ax.text(
            i - w / 2, va + sea + 0.15, f"{va:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp,
        )
        ax.text(
            i + w / 2, vf + sef + 0.15, f"{vf:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp,
        )

    ax.set_ylabel("分类性能/%", color="black", fontproperties=fp)
    ax.set_xlabel("方法", color="black", fontproperties=fp)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylim(*perf_ylim)
    ax.tick_params(axis="both", colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)

    ax2 = ax.twinx()
    (ln,) = ax2.plot(
        x, sops, color=SOP_LINE, marker="o", markersize=7,
        linewidth=1.8, linestyle="-", label="SOPs", zorder=4,
    )
    ax2.set_ylabel(r"SOPs/$10^{6}$", color="black", fontproperties=fp)
    ax2.tick_params(axis="y", colors="black")
    ax2.set_ylim(2.05, 2.40)
    for i, v in enumerate(sops):
        ax2.text(
            i + 0.08, v + 0.012, f"{v:.3f}",
            fontsize=8, color=SOP_LINE, ha="left", va="bottom", bbox=BBOX, fontproperties=fp,
        )

    ax.legend(
        [b1, b2, ln], ["准确率", "宏平均F1", "SOPs"],
        loc="lower left", frameon=True, fancybox=False, prop=fp,
    )
    apply_axis_font(ax, fp)
    apply_axis_font(ax2, fp)
    _panel_label(ax, "(a) 微观token评分消融", fp)

    # ---------- (b) 表4 宏观 W1–W3 ----------
    ax = axes[1]
    tags_w = ["W1", "W2", "W3"]
    acc_w = np.array([85.12, 85.39, 85.77])
    acc_w_sem = np.array([1.52, 1.29, 2.39])
    f1_w = np.array([84.31, 84.55, 84.84])
    f1_w_sem = np.array([2.13, 2.61, 2.57])
    ece = np.array([24.53, 22.55, 22.90])
    xw = np.arange(len(tags_w))

    b1 = ax.bar(
        xw - w / 2, acc_w, w, yerr=acc_w_sem, color=ACC_BAR, alpha=0.88,
        edgecolor="#222", linewidth=0.5, hatch="///", capsize=2.5,
        error_kw=err_kw, label="准确率", zorder=2,
    )
    b2 = ax.bar(
        xw + w / 2, f1_w, w, yerr=f1_w_sem, color=F1_BAR, alpha=0.95,
        edgecolor="#222", linewidth=0.5, hatch="...", capsize=2.5,
        error_kw=err_kw, label="宏平均F1", zorder=2,
    )
    for i, (va, vf, sea, sef) in enumerate(zip(acc_w, f1_w, acc_w_sem, f1_w_sem)):
        ax.text(
            i - w / 2, va + sea + 0.15, f"{va:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp,
        )
        ax.text(
            i + w / 2, vf + sef + 0.15, f"{vf:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp,
        )

    ax.set_ylabel("分类性能/%", color="black", fontproperties=fp)
    ax.set_xlabel("窗口筛选策略", color="black", fontproperties=fp)
    ax.set_xticks(xw)
    ax.set_xticklabels(tags_w)
    ax.set_ylim(*perf_ylim)
    ax.tick_params(axis="both", colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)

    ax2b = ax.twinx()
    (ln_e,) = ax2b.plot(
        xw, ece, color=ECE_LINE, marker="D", markersize=6.5,
        linewidth=1.8, linestyle="-", label="ECE", zorder=4,
    )
    ax2b.set_ylabel("ECE/%", color="black", fontproperties=fp)
    ax2b.tick_params(axis="y", colors="black")
    ax2b.set_ylim(20.5, 26.0)
    for i, v in enumerate(ece):
        ax2b.text(
            i + 0.08, v + 0.18, f"{v:.2f}",
            fontsize=8, color=ECE_LINE, ha="left", va="bottom", bbox=BBOX, fontproperties=fp,
        )

    ax.legend(
        [b1, b2, ln_e], ["准确率", "宏平均F1", "ECE"],
        loc="lower left", frameon=True, fancybox=False, prop=fp,
    )
    apply_axis_font(ax, fp)
    apply_axis_font(ax2b, fp)
    _panel_label(ax, "(b) 宏观窗口筛选消融", fp)

    # ---------- (c) 表5：leave-one-session-out（数据不变） ----------
    ax = axes[2]
    sessions = ["留出会话1", "留出会话2", "留出会话3"]
    l1 = np.array([59.11, 57.33, 64.44])
    l2 = np.array([58.22, 54.67, 70.67])
    l3 = np.array([59.67, 57.13, 68.70])
    sem_l1 = np.array([3.31, 4.68, 3.77])
    sem_l2 = np.array([4.14, 4.07, 4.40])
    sem_l3 = np.array([4.33, 4.99, 3.80])
    xs = np.arange(len(sessions))
    ww = 0.26

    ax.bar(
        xs - ww, l1, ww, yerr=sem_l1, color=L1_C, alpha=0.90, edgecolor="#222", linewidth=0.5,
        hatch="///", capsize=2.5, error_kw=err_kw, label="L1", zorder=2,
    )
    ax.bar(
        xs, l2, ww, yerr=sem_l2, color=L2_C, alpha=0.90, edgecolor="#222", linewidth=0.5,
        hatch="xxx", capsize=2.5, error_kw=err_kw, label="L2", zorder=2,
    )
    ax.bar(
        xs + ww, l3, ww, yerr=sem_l3, color=L3_C, alpha=0.90, edgecolor="#222", linewidth=0.5,
        hatch="...", capsize=2.5, error_kw=err_kw, label="L3", zorder=2,
    )
    for i in range(len(sessions)):
        ax.text(
            xs[i] - ww, l1[i] + sem_l1[i] + 0.6, f"{l1[i]:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp, zorder=5,
        )
        ax.text(
            xs[i], l2[i] + sem_l2[i] + 0.6, f"{l2[i]:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp, zorder=5,
        )
        ax.text(
            xs[i] + ww, l3[i] + sem_l3[i] + 0.6, f"{l3[i]:.2f}",
            ha="center", va="bottom", fontsize=8, color="#222", fontproperties=fp, zorder=5,
        )

    ax.set_ylabel("准确率/%", color="black", fontproperties=fp)
    ax.set_xlabel("测试会话", color="black", fontproperties=fp)
    ax.set_xticks(xs)
    ax.set_xticklabels(sessions)
    ax.set_ylim(45, 80)
    ax.tick_params(axis="both", colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, fancybox=False, fontsize=8, prop=fp)
    apply_axis_font(ax, fp)
    _panel_label(ax, "(c) 留一会话实验", fp)

    fig.tight_layout(w_pad=2.4)
    fig.subplots_adjust(bottom=0.20)
    save_figure(fig, os.path.join(out_dir, "fig_ablation_triplet"))
    plt.close(fig)
    print("OK: Fig.4 — Acc/Macro-F1 bars with SEM in (a)(b); (c) unchanged")


if __name__ == "__main__":
    out = os.environ.get("OUT_DIR", "./figures")
    plot_ablation_triplet(out_dir=out)
