"""First-place rewards for the search actor and the greedy checkpoint evaluations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import PercentFormatter

from .game import CLEAN_BONUS
from .game import COURSES

INK = "#133146"
SEA = "#007d73"
BLUE = "#346cc0"
ORANGE = "#c66b16"
GRID = "#dbe6eb"
TEXT = "#456072"


def panels(title: str, subtitle: str) -> tuple:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.18, wspace=0.25)
    fig.text(0.048, 0.91, title, size=17, weight="bold", color=INK)
    fig.text(0.048, 0.85, subtitle, size=11, color=TEXT)
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=TEXT, length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.85)
    return fig, axes


def finish(fig: plt.Figure, dest: Path, text: str) -> None:
    fig.text(0.048, 0.039, text, color=TEXT, size=9)
    fig.savefig(dest.with_suffix(".tmp.png"), dpi=150)
    dest.with_suffix(".tmp.png").replace(dest)
    plt.close(fig)


def selfplay(out: Path) -> None:
    rounds = []
    for folder in sorted(out.glob("round-*")):
        path = folder / "races.json"
        if path.exists():
            rounds.append(json.loads(path.read_text()))
        else:
            rows = [r for f in sorted((folder / "episodes").glob("*.json")) for r in json.loads(f.read_text())]
            if rows:
                rounds.append(rows)
    rows = [r for chunk in rounds for r in chunk]
    completed = [r for r in rows if not r["cutoff"]]
    if not completed:
        return
    frames = sum(r["frames"] for r in rows)
    first = sum(r["first"] for r in completed)
    clean = sum(r["clean_first"] for r in completed)
    fig, (a, b) = panels(
        "Excitebike  /  Self-play with MCTS and value estimates",
        f"{frames / 1e6:,.2f}M live frames     {len(completed):,} completed races     {first:,} firsts     {clean:,} clean firsts",
    )
    x = np.cumsum([r["frames"] for r in rows]) / 1e6
    step = max(64, round(len(rows) / 45))
    reward = np.asarray([r["reward"] if not r["cutoff"] else np.nan for r in rows])
    blocks = [slice(i, i + step) for i in range(0, len(rows), step)]
    xx = [x[s][-1] for s in blocks if np.isfinite(reward[s]).any()]
    yy = [np.nanmean(reward[s]) for s in blocks if np.isfinite(reward[s]).any()]
    a.axhline(1, color=TEXT, linestyle="--", linewidth=1)
    a.plot(xx, yy, marker="o", markersize=4, color=SEA, linewidth=2)
    a.set_xlim(0, max(0.1, x[-1] * 1.03))
    a.set_ylim(min(0.85, min(yy) - 0.045), 1 + CLEAN_BONUS + 0.01)
    a.set_title(f"Mean reward per race   {np.nanmean(reward):.3f}", loc="left", size=12, color=INK, weight="bold")
    a.xaxis.set_major_locator(MaxNLocator(6))
    a.set_xlabel("Live race frames (millions)", color=TEXT, labelpad=7)
    a.text(0.025, 0.925, f"Groups of up to {step:,} races", transform=a.transAxes, size=9, color=TEXT)
    groups = [[r for r in completed if (r["mode"], r["track"]) == c] for c in COURSES]
    offset = np.arange(len(COURSES))
    for key, name, color in (("first", "First", BLUE), ("clean_first", "Clean first", SEA)):
        b.bar(
            offset,
            [sum(r[key] for r in group) / len(group) if group else np.nan for group in groups],
            color=color,
            width=0.7,
            label=name,
        )
    b.set_xticks(offset, [f"{m}{t}" for m, t in COURSES])
    b.set_ylim(0, 1.03)
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.set_title("Firsts by course", loc="left", size=12, color=INK, weight="bold")
    b.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2, fontsize=9)
    finish(
        fig,
        out / "selfplay.png",
        f"First +1   ·   Clean first +{CLEAN_BONUS:g} extra   ·   A solo, B rivals   ·   Partial races excluded   ·   Search and replay frames excluded",
    )


def learning(history: list[dict], dest: Path) -> None:
    frames = [r["frames"] / 1e6 for r in history]
    scores = [r["validation"] for r in history]
    suites = ("delays", "tilt_challenge", "tilt_final")
    count = sum(scores[0][key]["starts"] for key in suites)
    fig, (a, b) = panels(
        "Excitebike  /  Greedy policy after self-play",
        f"{count} fixed validation starts per checkpoint     No search, exploration or retries",
    )
    for ax in (a, b):
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.set_xlim(-max(frames[-1], 1) * 0.02, max(frames[-1], 1) * 1.03)
        ax.set_xlabel("Live training frames (millions)", color=TEXT, labelpad=7)
    a.set_title("First in both races", loc="left", size=12, color=INK, weight="bold")
    b.set_title("Mean reward per scheduled race", loc="left", size=12, color=INK, weight="bold")
    for group, name, color in (((suites[0],), "Delayed start", BLUE), (suites[1:], "One wrong input", ORANGE)):
        n = sum(scores[0][key]["starts"] for key in group)
        for ax, metric, divisor in ((a, "pairs", n), (b, "reward", 2 * n)):
            y = [sum(s[key][metric] for key in group) / divisor for s in scores]
            ax.plot(frames, y, marker="o", markersize=5, linewidth=2, color=color, label=name)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_ylim(0, 1.04)
    b.set_ylim(0, 1 + CLEAN_BONUS + 0.01)
    a.legend(frameon=False, loc="lower left", fontsize=9)
    b.legend(frameon=False, loc="lower left", fontsize=9)
    finish(
        fig,
        dest,
        f"Only rank 1 wins. Clean firsts earn {1 + CLEAN_BONUS:g}. An unreached final scores zero. The separate confirmation set is excluded.",
    )
