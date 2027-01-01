"""Show self-play returns and both speed measures for the selected greedy policy."""

from __future__ import annotations

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import StrMethodFormatter

INK = "#182d43"
TEAL = "#007564"
BLUE = "#3058af"


def series(axis: Axes, title: str, x: list[float], y: list[int], color: str) -> None:
    axis.set_title(title, loc="left", weight="bold", fontsize=11, color=INK, pad=10)
    axis.plot(x, y, "o-", lw=2.2, color=color)
    for position, value in zip(x, y, strict=True):
        axis.annotate(
            f"{value:,}",
            (position, value),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
            weight="bold",
        )
    span = max(y) - min(y)
    axis.set_ylim(min(y) - max(0.35, span * 0.16), max(y) + max(0.75, span * 0.46))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=1))
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))


def plot(path: Path, batches: list[dict], policies: list[dict]) -> None:
    fig = Figure(figsize=(11, 8.35))
    top, ticks, frames = fig.subplots(3, 1, sharex=True, height_ratios=[1.55, 1, 1])
    fig.subplots_adjust(left=0.09, right=0.96, top=0.815, bottom=0.09, hspace=0.56)
    before, selected = policies[0], policies[-1]
    delta = selected["ticks"] - before["ticks"]
    saved = [before["frames"] - row["frames"] for row in policies]
    unit = "tick" if delta == 1 else "ticks"
    fig.text(0.09, 0.93, "SMB3   /   Time bonus in self-play", weight="bold", fontsize=19, color=INK)
    fig.text(
        0.09,
        0.884,
        f"{selected['wins']}/{selected['trials']} standard starts cleared  ·  {delta:+,} {unit} left  ·  {saved[-1]:,} fewer gameplay frames",
        fontsize=12,
        color=TEAL,
    )
    top.set_title("Mean return per completed MCTS attempt", loc="left", weight="bold", fontsize=11, color=INK, pad=10)
    x = [r["millions"] for r in batches]
    for key, label, color in [("standard_reward", "Standard", TEAL), ("mean_reward", "All training starts", BLUE)]:
        top.plot(x, [r[key] for r in batches], ".-", lw=1.6, label=label, color=color)
    top.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.005), frameon=False, borderaxespad=0, fontsize=10)
    top.set_ylim(min(-0.15, min(r["mean_reward"] for r in batches) - 0.07), 1.38)
    px = [s["millions"] for s in policies]
    series(
        ticks,
        "Policy alone   /   Total clock ticks left across standard starts",
        px,
        [s["ticks"] for s in policies],
        TEAL,
    )
    series(frames, "Policy alone   /   Gameplay frames saved since the start of training", px, saved, BLUE)
    frames.set_xlabel("Total emulator frames (millions)", color=INK)
    frames.set_xlim(-16, max(516, x[-1] + 16))
    for axis in (top, ticks, frames):
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#dce5ef", lw=0.8)
        axis.tick_params(length=0, colors=INK, pad=7)
    fig.savefig(path, dpi=135)
