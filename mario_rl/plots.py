"""Evaluate frozen training snapshots while the GPU moves to the next epoch."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from statistics import fmean

import numpy as np

from .evaluate import independent
from .evaluate import report
from .game import LEVELS
from .policy import Policy
from .runtime import Run
from .runtime import write_json

DELAYS = (0, 1, 12, 30)


def draw(path: Path, history: list[dict]) -> None:
    from matplotlib import pyplot as plt

    fig, (reward, clears) = plt.subplots(2, 1, figsize=(10, 6.3), sharex=True, layout="constrained")
    fig.suptitle("Greedy play during training", x=0.075, ha="left", weight="bold", size=17)
    reward.set_title(
        "One life per start  ·  32 levels  ·  delays of 0, 1, 12 and 30 frames  ·  no search",
        loc="left",
        color="#485769",
        fontsize=10,
        pad=14,
    )
    x = np.arange(len(history))
    labels = [str(row["epoch"]) for row in history]
    for axis in (reward, clears):
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#e4e9ef")
        axis.tick_params(length=0, pad=6, colors="#42536a")
    reward.plot(x, [row["reward"] for row in history], marker="o", ms=4, color="#126b66", lw=2)
    reward.set_ylabel("Mean discounted return\n(terminal runs)")
    reward.margins(y=0.2)
    clears.plot(x, [row["clears"] for row in history], marker="o", ms=4, color="#2e5baf", lw=2)
    clears.plot(x, [row["scored"] for row in history], color="#8b9bb3", ls=":", lw=1.5, label="Terminal runs")
    clears.set_ylim(-3, len(DELAYS) * len(LEVELS) + 6)
    clears.set_yticks(range(0, len(DELAYS) * len(LEVELS) + 1, 32))
    clears.set_ylabel("Clears out of 128")
    clears.set_xlabel("Evaluation checkpoints by training stage and epoch")
    clears.legend(frameon=False, loc="lower right")
    stride = max(1, len(x) // 20)
    clears.set_xticks(x[::stride], labels[::stride])
    for i, row in enumerate(history):
        if i and history[i - 1]["phase"] == row["phase"]:
            continue
        for axis in (reward, clears):
            if i:
                axis.axvline(i - 0.5, color="#61738a", lw=1, ls="--")
        reward.text(
            i,
            0.99,
            row["phase"],
            transform=reward.get_xaxis_transform(),
            fontsize=9,
            horizontalalignment="right" if i and i + 2 >= len(history) else "left",
            color="#2a3e55",
            va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.86),
        )
    fig.savefig(path, dpi=150)
    plt.close(fig)


class Probes:
    def __init__(self, run: Run) -> None:
        self.run = run
        self.queue = deque()
        self.history = []

    def add(self, net: Policy, phase: str, epoch: int) -> None:
        self.flush(False)
        path = self.run.out / f"probe-{len(self.history) + len(self.queue):04d}.pt"
        net.save(path)
        jobs = [self.run.submit(independent, path, level, DELAYS, False) for level in LEVELS]
        self.queue.append((path, phase, epoch, self.run.elapsed, jobs))

    def flush(self, all_pending: bool = True) -> None:
        while self.queue:
            path, phase, epoch, trained, jobs = self.queue[0]
            if not all_pending and len(self.queue) < 2 and not all(j.done() for j in jobs):
                break
            rows = [row for job in jobs for row in job.result()]
            path.unlink()
            self.queue.popleft()
            stats = report(rows, DELAYS)
            values = [row["discounted_return"] for row in rows if row["discounted_return"] is not None]
            point = dict(
                stats,
                phase=phase,
                epoch=epoch,
                reward=fmean(values) if values else None,
                scored=len(values),
                trained_seconds=trained,
                checked_seconds=self.run.elapsed,
            )
            at_zero = sum(row["clear"] for row in rows if row["delay"] == 0)
            if at_zero == len(LEVELS):
                self.run.milestones.setdefault("first_zero_delay_probe", point["checked_seconds"])
            if stats["perfect_levels"] == len(LEVELS):
                self.run.milestones.setdefault("first_128_probe", point["checked_seconds"])
            self.history.append(dict(point, zero_delay=at_zero))
            write_json(self.run.out / "rewards.json", self.history)
            draw(self.run.out / "rewards.png", self.history)
            print(f"{phase} {epoch}, greedy {stats['clears']}/{stats['starts']}, zero delay {at_zero}/32", flush=True)
