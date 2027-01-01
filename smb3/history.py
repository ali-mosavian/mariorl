"""Plot measured episode returns and greedy clears as each policy is fitted."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path

from mario_rl.runtime import write_json


def rank(summary: dict) -> tuple[bool, int, float]:
    wins = sum(summary[k]["wins"] for k in ("practice", "additional", "correction") if k in summary)
    return summary.get("campaign", {}).get("completed", False), wins, summary["practice"]["reward"]


@dataclass(slots=True)
class History:
    out: Path
    checkpoints: list[dict] = field(default_factory=list)
    rounds: list[dict] = field(default_factory=list)
    title: str = "SMB3  /  World 1"

    def evaluate(self, label: str, checkpoint: Path, summary: dict) -> None:
        self.checkpoints.append(dict(label=label, path=str(checkpoint.relative_to(self.out)), **summary))
        self.save()

    def collect(self, status: dict) -> None:
        self.rounds.append(dict(checkpoint=len(self.checkpoints) - 1, **status))
        self.save()

    def best(self) -> Path:
        # Prefer the newer model on ties. Only training conditions and the uninterrupted campaign count.
        return self.out / max(reversed(self.checkpoints), key=rank)["path"]

    def save(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter

        write_json(self.out / "history.json", dict(checkpoints=self.checkpoints, rounds=self.rounds))
        fig, (reward, cleared) = plt.subplots(2, 1, figsize=(11, 6.5), layout="constrained", sharex=True)
        fig.suptitle(self.title, fontsize=16, fontweight="bold")
        reward.set(ylabel="Mean return", ylim=(-1.05, 1.05), yticks=[-1, -0.5, 0, 0.5, 1])
        reward.set_title("Clear +1     Death −1     Unfinished 0", fontsize=10)
        cleared.set(ylabel="Clear rate", ylim=(-0.03, 1.04))
        cleared.yaxis.set_major_formatter(PercentFormatter(1))
        labels = [r["label"] for r in self.checkpoints]
        for ax in (reward, cleared):
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
        for key, label, color in (
            ("practice", "Policy · teacher starts", "#10689a"),
            ("additional", "Policy · other training starts", "#087859"),
            ("correction", "Policy · forced mistakes", "#8d469e"),
            ("round", "MCTS · self-play", "#b64c1d"),
        ):
            points = (
                [(s["checkpoint"], s) for s in self.rounds]
                if key == "round"
                else [(i, r[key]) for i, r in enumerate(self.checkpoints) if key in r and r[key]["trials"]]
            )
            if points:
                indices, series = zip(*points, strict=True)
                reward.plot(indices, [s["reward"] for s in series], "o-", color=color, label=label)
                cleared.plot(indices, [s["wins"] / s["trials"] for s in series], "o-", color=color)
        cleared.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        reward.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), frameon=False, ncol=4, fontsize=9)
        fig.savefig(self.out / "rewards.png", dpi=150)
        plt.close(fig)
