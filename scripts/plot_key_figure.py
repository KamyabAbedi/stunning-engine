"""Key figure: estimated challenge probability on missing landmarks, by overtness and source.

Reads the emmeans tables written by scripts/glmm.R:
  outputs/stats/m1_probabilities.csv          (panel b: human first turn, lower bound)
  outputs/stats/robust_challenged_2turn.csv   (panel a: human within two turns, main)
Writes outputs/figures/key_figure_challenge_by_overtness.png

usage: uv run python scripts/plot_key_figure.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

STATS = Path("outputs/stats")
OUT = Path("outputs/figures/key_figure_challenge_by_overtness.png")
ORDER = ["human", "gemma4_12b", "qwen3_5_9b", "molmo2_o_7b"]
NAMES = {
    "human": "Human follower",
    "gemma4_12b": "Gemma 4 12B",
    "qwen3_5_9b": "Qwen3.5-9B",
    "molmo2_o_7b": "Molmo 2-O 7B",
}
COLORS = {
    "human": "#222222",
    "gemma4_12b": "#0072B2",
    "qwen3_5_9b": "#E69F00",
    "molmo2_o_7b": "#009E73",
}
MARKERS = {"human": "o", "gemma4_12b": "s", "qwen3_5_9b": "D", "molmo2_o_7b": "^"}
OFFSET = {"human": -0.09, "gemma4_12b": -0.03, "qwen3_5_9b": 0.03, "molmo2_o_7b": 0.09}
LEVELS = ["asked", "asserted", "presupposed"]
XTICKS = ["asked\n(n = 154)", "asserted\n(n = 34)", "presupposed\n(n = 54)"]


def panel(ax, table: pl.DataFrame, title: str, letter: str) -> None:
    x = np.arange(len(LEVELS))
    for s in ORDER:
        rows = {
            r["overtness"]: r for r in table.filter(pl.col("source") == s).iter_rows(named=True)
        }
        p = np.array([rows[lv]["prob"] for lv in LEVELS])
        lo = np.array([rows[lv]["asymp.LCL"] for lv in LEVELS])
        hi = np.array([rows[lv]["asymp.UCL"] for lv in LEVELS])
        xs = x + OFFSET[s]
        human = s == "human"
        ax.plot(
            xs,
            p,
            color=COLORS[s],
            lw=2.0 if human else 1.3,
            marker=MARKERS[s],
            ms=5 if human else 4.5,
            label=NAMES[s],
            zorder=3 if human else 2,
        )
        ax.vlines(xs, lo, hi, color=COLORS[s], lw=1.0, alpha=0.8, zorder=1)
    ax.set_xticks(x, XTICKS, fontsize=7)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_title(title, loc="left", fontsize=9)
    ax.text(
        -0.15 if letter == "a" else -0.1,
        1.02,
        letter,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
        }
    )
    a = pl.read_csv(STATS / "m1_probabilities.csv")
    b = pl.read_csv(STATS / "robust_challenged_2turn.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True, gridspec_kw={"wspace": 0.25})
    panel(axes[0], b, "Presupposed landmarks challenged least", "a")
    panel(axes[1], a, "Human first turn only (lower bound)", "b")
    axes[0].set_ylabel("Estimated probability of a challenge")
    fig.supxlabel("How the giver introduced the missing landmark", y=-0.1, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.07),
        handlelength=1.6,
        columnspacing=1.4,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print("->", OUT)


if __name__ == "__main__":
    main()
