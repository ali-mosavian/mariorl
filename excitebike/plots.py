"""Plot the greedy student's first-place reward at each checkpoint."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .game import COURSES


def plot(history: list[dict], path: Path) -> None:
    labels = ["Final" if "standard_accuracy" in row else str(row["epoch"]) for row in history]
    n = len(COURSES)
    total = history[0]["starts"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), facecolor="#fafbfc")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.23, top=0.69, wspace=0.24)
    fig.text(0.035, 0.9, "Excitebike    /    First-place reward", weight="bold", fontsize=17, color="#122636")
    fig.text(
        0.035,
        0.84,
        f"Greedy play, no search     •     {history[-1]['updates']:,} updates     •     {history[-1]['accuracy']:.2%} of training moves matched",
        color="#435c68",
    )
    a.set_title(f"Firsts across {total} starts", loc="left", fontsize=12, weight="bold", pad=10)
    b.set_title("First in both races by start timing", loc="left", fontsize=12, weight="bold", pad=10)
    for field, label, colour in (
        ("challenges", "Challenge", "#146a8e"),
        ("finals", "Final race", "#c65619"),
        ("pairs", "Both", "#483891"),
    ):
        a.plot(labels, [e[field] / e["starts"] for e in history], color=colour, lw=2, marker="o", label=label)
    b.plot(labels, [e["standard"] / n for e in history], color="#076d67", lw=2, marker="o", label=f"Standard ({n})")
    b.plot(
        labels,
        [(e["pairs"] - e["standard"]) / (e["starts"] - n) for e in history],
        color="#9b4168",
        lw=2,
        marker="o",
        label=f"Shifted ({total - n})",
    )
    for ax in a, b:
        ax.spines[:].set_visible(False)
        ax.set_ylim(-0.02, 1.05)
        ax.set_facecolor("#fafbfc")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color="#d9e3e7")
        ax.set_xlabel("Training checkpoint (epoch)")
        ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.23), frameon=False, ncol=3, fontsize=9)
    if "standard_accuracy" in history[-1]:
        extra = history[-1]["updates"] - history[-2]["updates"]
        fig.text(
            0.035,
            0.038,
            f"The final checkpoint adds {extra} updates on standard starts and uninterrupted races.",
            color="#536672",
            fontsize=9,
        )
    fig.savefig(path, dpi=150)
    plt.close(fig)
