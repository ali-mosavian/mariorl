"""Counts for completed attempts, shared by training and evaluation."""

import csv
from collections import Counter
from dataclasses import astuple
from dataclasses import dataclass
from dataclasses import fields
from pathlib import Path

from mario_rl.core.reward_plot import RewardPlot


class LevelRates:
    def __init__(self) -> None:
        self.attempts: Counter[tuple[int, int]] = Counter()
        self.clears: Counter[tuple[int, int]] = Counter()
        self.sequences: dict[tuple[int, int], set[str]] = {}

    def record(self, level: tuple[int, int], clear: bool, *, sequence: str | None = None) -> None:
        self.attempts[level] += 1
        self.clears[level] += int(clear)
        if sequence is not None:
            wins = self.sequences.setdefault(level, set())
            if clear:
                wins.add(sequence)

    def write(self, path: Path) -> None:
        # A dashboard may read the previous totals while the next batch finishes.
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            header = ["level", "clears", "attempts", "clear_pct"]
            if self.sequences:
                header.append("winning_sequences")
            writer.writerow(header)
            for level, count in sorted(self.attempts.items()):
                won = self.clears[level]
                row = [f"{level[0]}-{level[1]}", str(won), str(count), f"{100 * won / count:.2f}"]
                if self.sequences:
                    row.append(str(len(self.sequences[level])) if level in self.sequences else "")
                writer.writerow(row)
        tmp.replace(path)


@dataclass(frozen=True, slots=True)
class Attempt:
    world: int
    stage: int
    flags: int
    deaths: int
    timeouts: int
    x_pos: int
    speed: float
    reward: float
    restored: bool

    @classmethod
    def finish(cls, info: dict, reward: float, elapsed: int, *, start_x: int, restored: bool = False) -> "Attempt":
        won = bool(info["flag_get"])
        timeout = not won and bool(info.get("is_timeout", info["time"] == 0))
        x = int(info["x_pos"])
        return cls(
            int(info["world"]),
            int(info["stage"]),
            int(won),
            int(not won and not timeout),
            int(timeout),
            x,
            (x - start_x) / max(1, elapsed),
            float(reward),
            restored,
        )


ATTEMPT_FIELDS = ("steps", *(f.name for f in fields(Attempt)))


class AttemptLog:
    def __init__(self, directory: Path, worker_id: int = 0) -> None:
        self.path = directory / f"attempts_{worker_id}.csv"
        self.rates = LevelRates()
        self.pending: list[tuple] = []

    def record(self, steps: int, attempt: Attempt) -> None:
        self.pending.append((steps, *astuple(attempt)))
        if not attempt.restored:
            self.rates.record((attempt.world, attempt.stage), bool(attempt.flags))

    def flush(self) -> None:
        if not self.pending:
            return
        with self.path.open("a", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            if not stream.tell():
                writer.writerow(ATTEMPT_FIELDS)
            writer.writerows(self.pending)
        self.pending.clear()


class DistributedRates:
    def __init__(self, directory: Path, title: str = "Distributed training") -> None:
        self.directory = directory
        self.rates = LevelRates()
        self.offsets: dict[Path, int] = {}
        self.rewards = RewardPlot(directory / "rewards.png", title)

    def refresh(self, *, final: bool = False) -> None:
        fresh = []
        for path in self.directory.glob("attempts_*.csv"):
            offset = self.offsets.get(path, 0)
            with path.open("rb") as stream:
                stream.seek(offset)
                # The worker may still be writing the last line.
                data, end, _ = stream.read().rpartition(b"\n")
            if not end:
                continue
            rows = csv.DictReader(data.decode().splitlines(), fieldnames=ATTEMPT_FIELDS if offset else None)
            for row in rows:
                if row["restored"] == "False":
                    self.rates.record((int(row["world"]), int(row["stage"])), row["flags"] == "1")
                    fresh.append((float(row["reward"]), row["flags"] == "1"))
            self.offsets[path] = offset + len(data) + 1
        self.rates.write(self.directory / "levels.csv")
        self.rewards.record(fresh)
        if final:
            self.rewards.flush()
