"""Fig.3 SEED accuracy–efficiency trade-off — scatter panels (a) SOPs, (b) energy."""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from journal_plot_style import (
    SOP_COLOR,
    SWEET_COLOR,
    apply_axis_font,
    fp_text,
    save_figure,
    setup_journal_fonts,
)


def _panel_label(ax, text, fp):
    ax.text(
        0.5, -0.24, text,
        transform=ax.transAxes, ha="center", va="top",
        fontsize=11, fontweight="bold", fontproperties=fp, color="black",
    )


def plot_seed_config_tradeoff(out_dir="./figures"):
    os.makedirs(out_dir, exist_ok=True)
    setup_journal_fonts()
    fp = fp_text()

    # Per-config label placement; rightmost point uses left-side label to avoid clipping
    label_placements = {
        "Dense":     {"dx_frac": -0.04, "dy": 0.45, "ha": "right", "va": "bottom"},  # upper-left
        "Macro":     {"dx_frac": -0.05, "dy": -0.55, "ha": "right", "va": "top"},     # lower-left
        "STR":       {"dx_frac": 0.04, "dy": 0.45, "ha": "left", "va": "bottom"},    # upper-right
        "EEG-aware": {"dx_frac": 0.04, "dy": 0.50, "ha": "left", "va": "bottom"},    # upper-right
    }

    configs = [
        {
            "label": "Dense",
            "acc": 85.19, "sem": 2.02, "sops": 3.163, "energy": 6.744,
            "marker": "o", "color": SOP_COLOR, "ms": 8,
        },
        {
            "label": "Macro",
            "acc": 85.04, "sem": 2.27, "sops": 3.026, "energy": 6.505,
            "marker": "s", "color": "#7F8C8D", "ms": 8,
        },
        {
            "label": "STR",
            "acc": 85.18, "sem": 2.25, "sops": 2.314, "energy": 4.305,
            "marker": "^", "color": "#27AE60", "ms": 8,
        },
        {
            "label": "EEG-aware",
            "acc": 85.77, "sem": 2.39, "sops": 2.138, "energy": 1.960,
            "marker": "*", "color": SWEET_COLOR, "ms": 14,
        },
    ]

    acc = np.array([c["acc"] for c in configs])
    sem = np.array([c["sem"] for c in configs])
    sops = np.array([c["sops"] for c in configs])
    energy = np.array([c["energy"] for c in configs])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))

    for ax, xvals, xlabel in zip(
        axes,
        [sops, energy],
        [r"SOPs/$10^{6}$", "能耗代理/μJ"],
    ):
        # light dashed guide (not implying continuous process)
        ax.plot(
            xvals, acc, color="#BBBBBB", linestyle="--", linewidth=1.0,
            zorder=1, alpha=0.7,
        )

        for i, c in enumerate(configs):
            ax.errorbar(
                xvals[i], c["acc"], yerr=c["sem"],
                fmt=c["marker"], color=c["color"], markersize=c["ms"],
                markeredgecolor=c["color"], markeredgewidth=0.8 if c["marker"] != "*" else 0,
                linewidth=0, capsize=3, elinewidth=0.9, zorder=3,
            )
            lp = label_placements[c["label"]]
            xspan = max(xvals.max() - xvals.min(), 1e-9)
            if c["label"] == "Dense":
                # above blue circle; slight right shift so text does not sit over Macro
                ax.text(
                    xvals[i] + 0.03 * xspan, 85.6, c["label"],
                    fontsize=8, fontproperties=fp, color="#333",
                    ha="left", va="bottom", clip_on=False, zorder=5,
                )
            else:
                dx = lp["dx_frac"] * xspan
                dy = lp["dy"]
                ax.text(
                    xvals[i] + dx, c["acc"] + dy, c["label"],
                    fontsize=8, fontproperties=fp, color="#333",
                    ha=lp["ha"], va=lp["va"], clip_on=False, zorder=4,
                )

        # fixed right limits so rightmost labels stay clear of the frame
        if xlabel.startswith("SOPs"):
            ax.set_xlim(xvals.min() - 0.08 * xspan, 3.35)
        else:
            ax.set_xlim(xvals.min() - 0.08 * xspan, 7.40)

        ax.set_xlabel(xlabel, color="black", fontproperties=fp)
        ax.set_ylabel("准确率/%", color="black", fontproperties=fp)
        ax.set_ylim(80, 90)
        ax.tick_params(axis="both", colors="black")
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
        ax.set_axisbelow(True)
        apply_axis_font(ax, fp)

    _panel_label(axes[0], "(a) Accuracy与SOPs的关系", fp)
    _panel_label(axes[1], "(b) Accuracy与能耗代理的关系", fp)

    fig.tight_layout(w_pad=2.6)
    fig.subplots_adjust(bottom=0.22)
    save_figure(fig, os.path.join(out_dir, "fig_seed_config_tradeoff"), pad_inches=0.25)
    plt.close(fig)
    print("OK: Fig.3 redesigned as accuracy–efficiency scatter (a) SOPs (b) energy")


if __name__ == "__main__":
    out = os.environ.get("OUT_DIR", "./figures")
    plot_seed_config_tradeoff(out_dir=out)
