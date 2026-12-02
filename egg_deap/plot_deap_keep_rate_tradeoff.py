"""Fig.2 DEAP token-retention (r): (a) accuracy; (b) SOPs — two clean panels."""
from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

# allow import from eeg_seed when run from egg_deap
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eeg_seed"))
from journal_plot_style import (  # noqa: E402
    ACC_COLOR,
    ENERGY_COLOR,
    apply_axis_font,
    fp_text,
    save_figure,
    setup_journal_fonts,
)


def _panel_label(ax, text, fp):
    """Centered panel label under each subplot (not only in the caption)."""
    ax.text(
        0.5, -0.28, text,
        transform=ax.transAxes, ha="center", va="top",
        fontsize=11, fontweight="bold", fontproperties=fp, color="black",
    )


def plot_deap_keep_rate_tradeoff(out_dir="./figures"):
    os.makedirs(out_dir, exist_ok=True)
    setup_journal_fonts()
    fp = fp_text()

    # token retention rate r (formerly keep_rate); Acc = mean±SEM from Table 1
    r_vals = np.array([1.00, 0.75, 0.50, 0.25])
    x = np.arange(len(r_vals))

    valence = {
        "acc": np.array([77.74, 78.42, 78.79, 77.37]),
        "acc_sem": np.array([1.17, 1.22, 1.20, 1.24]),
        "sops": np.array([14.664, 10.529, 7.874, 4.472]),
    }
    arousal = {
        "acc": np.array([74.23, 74.31, 73.97, 74.31]),
        "acc_sem": np.array([1.04, 1.11, 1.06, 1.06]),
        "sops": np.array([14.753, 10.666, 7.937, 4.529]),
    }

    # Valence: solid + ○ ; Arousal: solid + □  (no *, +, ×)
    c_v, c_a = ACC_COLOR, ENERGY_COLOR
    mk_v, mk_a = "o", "s"

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.15), sharex=True)

    # ---------- (a) classification accuracy ----------
    ax = axes[0]
    ax.errorbar(
        x, valence["acc"], yerr=valence["acc_sem"],
        color=c_v, marker=mk_v, markersize=7, linewidth=1.8, linestyle="-",
        capsize=3, elinewidth=0.9, label="效价（Valence）", zorder=4,
    )
    ax.errorbar(
        x, arousal["acc"], yerr=arousal["acc_sem"],
        color=c_a, marker=mk_a, markersize=7, linewidth=1.8, linestyle="-",
        capsize=3, elinewidth=0.9, label="唤醒度（Arousal）", zorder=4,
    )
    ax.set_ylabel("准确率/%", color="black", fontproperties=fp)
    ax.set_xlabel("token保留率 r", color="black", fontproperties=fp)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:.2f}" for k in r_vals])
    ymin = min(
        (valence["acc"] - valence["acc_sem"]).min(),
        (arousal["acc"] - arousal["acc_sem"]).min(),
    ) - 0.6
    ymax = max(
        (valence["acc"] + valence["acc_sem"]).max(),
        (arousal["acc"] + arousal["acc_sem"]).max(),
    ) + 1.0
    ax.set_ylim(ymin, ymax)
    ax.tick_params(axis="both", colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, fancybox=False, prop=fp)
    apply_axis_font(ax, fp)
    _panel_label(ax, "(a) 分类准确率", fp)

    # ---------- (b) synaptic operations ----------
    ax = axes[1]
    ax.plot(
        x, valence["sops"], color=c_v, marker=mk_v, markersize=7,
        linewidth=1.8, linestyle="-", label="效价（Valence）", zorder=4,
    )
    ax.plot(
        x, arousal["sops"], color=c_a, marker=mk_a, markersize=7,
        linewidth=1.8, linestyle="-", label="唤醒度（Arousal）", zorder=4,
    )
    ax.set_ylabel(r"SOPs/$10^{6}$", color="black", fontproperties=fp)
    ax.set_xlabel("token保留率 r", color="black", fontproperties=fp)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:.2f}" for k in r_vals])
    sops_max = max(valence["sops"].max(), arousal["sops"].max())
    ax.set_ylim(0, sops_max * 1.15)
    ax.tick_params(axis="both", colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, fancybox=False, prop=fp)
    apply_axis_font(ax, fp)
    _panel_label(ax, "(b) 突触操作数", fp)

    fig.tight_layout(w_pad=2.4)
    fig.subplots_adjust(bottom=0.22)
    save_figure(fig, os.path.join(out_dir, "fig_deap_keep_rate_tradeoff"))
    plt.close(fig)
    print("OK: Fig.2 redesigned as (a) Acc±SEM  (b) SOPs — no Energy / no sweet-spot star")


if __name__ == "__main__":
    out = os.environ.get("OUT_DIR", "./figures")
    plot_deap_keep_rate_tradeoff(out_dir=out)
