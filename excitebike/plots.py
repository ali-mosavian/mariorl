"""Track the first-place reward of the greedy student during imitation training."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(history: list[dict], path: Path) -> None:
    updates = [e["updates"] for e in history]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    fig.suptitle("Excitebike    /    greedy policy, no search", fontsize=15, fontweight="bold")
    for field, label, colour in (
        ("challenges", "Challenge", "#146a8e"),
        ("finals", "Final", "#db711f"),
        ("pairs", "Both", "#483891"),
    ):
        ax.plot(updates, [e[field] / e["starts"] for e in history], color=colour, lw=2, marker="o", label=label)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    ax.set_title(f"First-place reward over {history[0]['starts']} starts")
    bx.plot(updates, [e["accuracy"] for e in history], color="#14836e", lw=2, marker="o")
    bx.set_title("Exact actions matched in training")
    for a in ax, bx:
        a.spines[["top", "right"]].set_visible(False)
        a.set_ylim(0, 1.05)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.grid(axis="y", alpha=0.25)
        a.set_xlabel("Optimizer updates")
        a.ticklabel_format(axis="x", style="plain")
    fig.savefig(path, dpi=150)
    plt.close(fig)
