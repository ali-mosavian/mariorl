"""Plot measured greedy rewards and fight outcomes at each checkpoint."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from statistics import fmean

import numpy as np

from mario_rl.runtime import write_json

from .policy import Network
from .robustness import bells
from .robustness import trial


def draw(path: Path, history: list[dict]) -> None:
    from matplotlib import pyplot as plt

    fig, (reward, wins) = plt.subplots(1, 2, figsize=(10, 3.9))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.68, bottom=0.16, wspace=0.24)
    fig.text(0.06, 0.88, "Punch-Out!!    /    Greedy play during training", fontsize=17, weight="bold", color="#12283d")
    bouts = len(history[0]["bouts"])
    fig.text(
        0.06,
        0.80,
        f"{bouts} independent starts from the opening bell   ·   Full rendering   ·   No search",
        color="#50667c",
        fontsize=10,
    )
    x = np.arange(len(history))
    for axis, key, label, color in (
        (reward, "reward", "Mean fight reward", "#087569"),
        (wins, "wins", "Bouts won", "#2358ad"),
    ):
        values = [r[key] for r in history]
        axis.set_title(label, loc="left", fontsize=11, weight="bold", pad=10)
        axis.plot(x, values, marker="o", color=color, lw=2.5)
        axis.set_xticks(x, [r["stage"] for r in history])
        axis.margins(x=0.11, y=0.25)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dce6ec")
        axis.tick_params(length=0, pad=6, labelsize=9, colors="#50667c")
        axis.spines[:].set_visible(False)
        for i, value in enumerate(values):
            axis.annotate(
                f"{value:.0f}",
                (i, value),
                xytext=(0, -17 if value < 0 else 9),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
    wins.set_yticks(sorted({0, bouts // 4, bouts // 2, bouts * 3 // 4, bouts}))
    wins.set_ylim(-0.3, bouts + 2.5)
    fig.savefig(path, dpi=160)
    plt.close(fig)


class Probes:
    def __init__(self, out: Path, controls: bytes, bouts: int) -> None:
        self.out = out
        self.openings = list(bells(controls, bouts))
        self.history: list[dict] = []

    def record(self, net: Network, stage: str) -> None:
        actor = deepcopy(net).cpu().eval()
        rows = [trial(start, actor) for start in self.openings]
        wins = sum(r["result"] == "WON" for r in rows)
        reward = fmean(r["reward"] for r in rows)
        self.history.append(dict(stage=stage, wins=wins, reward=reward, bouts=rows))
        print(f"{stage} won {wins}/{len(rows)}, mean reward {reward:.2f}", flush=True)
        write_json(self.out / "progress.json", self.history)
        draw(self.out / "rewards.png", self.history)
