"""Write live reward and clear-rate measurements without a display server."""

from __future__ import annotations

import csv
import time
from dataclasses import astuple
from dataclasses import dataclass
from itertools import pairwise
from math import nan
from pathlib import Path
from statistics import fmean

from mario_rl.core.config import LEVEL_DISCOUNT

RETURN_LABEL = f"Mean discounted return  ·  γ = {LEVEL_DISCOUNT:g}"


@dataclass(frozen=True, slots=True)
class Point:
    step: int
    attempts: int
    scored: int
    mean: float | None
    clears: int

    @property
    def pct(self) -> float:
        return 100 * self.clears / self.attempts


class RewardPlot:
    def __init__(
        self,
        path: Path,
        title: str,
        *,
        xlabel: str = "Fresh lives completed",
        ylabel: str = "Mean episode reward",
        detail: str = "Each point covers the new lives since the previous reading.",
        index: str = "episodes",
        seconds: float = 30,
        publish_from: int | None = None,
    ) -> None:
        self.path = path
        self.title = title
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.detail = detail
        self.index = index
        self.seconds = seconds
        self.publish_from = publish_from
        self.points: list[Point] = []
        self.drawn = 0
        self.last = -float("inf")

    def record(self, results: list[tuple[float | None, bool]], *, step: int | None = None) -> None:
        if not results:
            return
        if step is None:
            step = (self.points[-1].step if self.points else 0) + len(results)
        if self.points and step <= self.points[-1].step:
            raise ValueError(f"Reward samples out of order at {step}")
        rewards = [v for v, _ in results if v is not None]
        item = Point(
            step, len(results), len(rewards), fmean(rewards) if rewards else None, sum(int(w) for _, w in results)
        )
        self.points.append(item)
        # A resumed run replays cached rounds. Keep the last complete plot until it catches up.
        if self.publish_from is not None and step < self.publish_from:
            return
        path = self.path.with_suffix(".csv")
        if len(self.points) == 1 or self.publish_from is not None:
            tmp = path.with_suffix(".csv.tmp")
            with tmp.open("w", newline="") as stream:
                out = csv.writer(stream, lineterminator="\n")
                out.writerow([self.index, "attempts", "scored", "mean_reward", "clears", "clear_pct"])
                out.writerows([*astuple(p), p.pct] for p in self.points)
            tmp.replace(path)
            self.publish_from = None
        else:
            with path.open("a", newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerow([*astuple(item), item.pct])
        if time.monotonic() - self.last >= self.seconds:
            self.flush()

    def flush(self) -> None:
        if self.drawn == len(self.points) or self.publish_from is not None:
            return
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
        from matplotlib.ticker import PercentFormatter

        figure = Figure(figsize=(9, 5.3), dpi=135, facecolor="white")
        canvas = FigureCanvasAgg(figure)
        top, bottom = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.45, 1]})
        figure.subplots_adjust(top=0.76, bottom=0.14, left=0.11, right=0.96, hspace=0.57)
        ink, muted = "#172b40", "#475d72"
        figure.text(0.048, 0.905, self.title, color=ink, size=17, weight="bold")
        missing = sum(p.attempts - p.scored for p in self.points)
        note = f"   ·   {missing:,} unscored" if missing else ""
        figure.text(0.049, 0.85, self.detail + note, color=muted, size=10)
        steps = [p.step for p in self.points]
        returns = [nan if p.mean is None else p.mean for p in self.points]
        rates = [p.pct for p in self.points]
        for ax, label, values, color in (
            (top, self.ylabel, returns, "#3250b6"),
            (bottom, "Clear rate", rates, "#00796b"),
        ):
            ax.set_title(label, loc="left", fontsize=11, color=ink, weight="bold", pad=10)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelcolor=muted, labelsize=9, pad=6)
            ax.grid(axis="y", color="#dde6ed", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.margins(x=0.05 if len(steps) <= 8 else 0.01, y=0.12)
            ax.plot(steps, values, color=color, lw=1.8, marker="o" if len(steps) < 40 else None, ms=4)
            ax.plot(steps[-1], values[-1], "o", ms=6, color=color)
            last = values[-1]
            text = "Unscored" if last != last else f"{last:.1f}%" if ax is bottom else f"{last:,.2f}"
            ax.set_title(text, loc="right", fontsize=11, color=color, weight="bold", pad=10)
        top.yaxis.set_major_locator(MaxNLocator(5))
        if not any(p.scored for p in self.points):
            top.set_yticks([])
            top.text(0.5, 0.5, "No terminal returns yet", ha="center", color=muted, transform=top.transAxes)
        bottom.set_ylim(-7, 107)
        bottom.set_yticks([0, 50, 100])
        bottom.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        bottom.set_xlabel(self.xlabel, color=muted, labelpad=9, fontsize=10)
        # A drop from 160 to 157 wins is only two pixels on the full percentage axis.
        if len(steps) <= 8 and all(b - a >= 0.1 * (steps[-1] - steps[0]) for a, b in pairwise(steps)):
            bottom.set_xticks(steps)
            for point in self.points:
                below = point.pct >= 75
                bottom.annotate(
                    f"{point.clears}/{point.attempts}",
                    (point.step, point.pct),
                    xytext=(0, -9 if below else 9),
                    textcoords="offset points",
                    va="top" if below else "bottom",
                    ha="center",
                    color=ink,
                    fontsize=9,
                )
        else:
            bottom.xaxis.set_major_locator(MaxNLocator(8, integer=True))
        # A dashboard can read the previous image while the next one renders.
        tmp = self.path.with_suffix(".png.tmp")
        canvas.print_png(tmp)
        tmp.replace(self.path)
        figure.clear()
        self.last = time.monotonic()
        self.drawn = len(self.points)
