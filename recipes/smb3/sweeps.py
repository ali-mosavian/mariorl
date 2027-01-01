"""Allocate complete first-life games. Gameplay length selects extra work, physical cost selects a worker."""

from __future__ import annotations

import random
import sys
from collections import Counter
from collections import deque
from pathlib import Path
from statistics import median

from batches import guided
from mario_single_env import FrameBudget

from smb3.collect import Start
from smb3.policy import actor
from smb3.scenarios import training_start
from smb3.survey import Settings
from smb3.survey import attempt


def play_trial(start: Start, index: int, trial: dict, settings: Settings, out: Path, checkpoint: Path) -> dict:
    # settings.limit bounds live play. Use the physical counter only as a meter so search and replay can finish.
    meter = FrameBudget(sys.maxsize)
    row = attempt(start, index, trial["delay"], settings, out, meter, guide=actor(checkpoint), mistake=trial["mistake"])
    if row is None or row["interrupted"]:
        raise RuntimeError(f"Incomplete trial for {start.course.name}")
    row["extra"] = trial["extra"]
    return dict(course=start.course.name, used=meter.used, rendered=meter.rendered, rows=[row])


def check_trial(trial: dict, report: dict) -> None:
    rows = report["rows"]
    if len(rows) != 1 or rows[0]["interrupted"] or any(rows[0][key] != value for key, value in trial.items()):
        raise ValueError("Expected one complete trial with the scheduled start")
    if any(rows[0][field] != report[field] for field in ("used", "rendered")):
        raise ValueError("Trial counters do not match worker report")


def balance(jobs: list[tuple[int, dict, float]], roles: list[str], streams: list[int], rates: list[int]) -> dict:
    slots = [(name, rate) for name, n, rate in zip(roles, streams, rates, strict=True) for _ in range(n)]
    if not slots or min(rates) <= 0 or min(streams) <= 0:
        raise ValueError("Every host needs a positive core count and speed")
    ready = [0.0] * len(slots)
    groups = {name: [] for name in roles}
    for key, trial, cost in sorted(jobs, key=lambda job: -job[2]):
        i = min(range(len(slots)), key=lambda i: ready[i] + cost / slots[i][1])
        name, rate = slots[i]
        ready[i] += cost / rate
        groups[name].append((key, trial))
    return groups


class Sweeps:
    def __init__(self, names: list[str], schedule: dict, reference: dict[str, dict]) -> None:
        self.names = names
        self.schedule = schedule
        config = schedule["sweep"]
        self.extras = round(len(names) * config["extra_fraction"])
        if not 0 <= self.extras <= len(names) or config["history"] < 1 or schedule["stride"] < 2 * len(names):
            raise ValueError("Invalid sweep configuration")
        self.clears = {k: deque(maxlen=config["history"]) for k in names}
        self.reference: dict[str, int] = {}
        self.set_policy(reference)
        self.costs: dict[str, deque] = {k: deque(maxlen=config["history"]) for k in names}

    def set_policy(self, reference: dict[str, dict]) -> None:
        if set(reference) != set(self.names) or any(
            row["result"] != "WIN" or row["frames"] <= 0 for row in reference.values()
        ):
            raise ValueError("Need a verified policy clear for every course")
        self.reference = {name: row["frames"] for name, row in reference.items()}

    def length(self, name: str) -> float:
        recent = self.clears[name]
        current = self.reference[name]
        return (current + median(recent)) / 2 if recent else current

    def seed(self, turn: int) -> int:
        return self.schedule["seed"] + (turn - 1) * self.schedule["stride"]

    def ranked(self, turn: int) -> list[int]:
        order = list(range(len(self.names)))
        random.Random(self.seed(turn)).shuffle(order)
        return sorted(order, key=lambda i: -self.length(self.names[i]))

    def allocation(self, turn: int) -> list[dict]:
        names = (self.names[i] for i in self.ranked(turn))
        return [
            dict(
                sweep=turn,
                rank=rank,
                course=name,
                policy_frames=self.reference[name],
                median_recent=median(self.clears[name]) if self.clears[name] else None,
                ranking_frames=self.length(name),
                extra=int(rank <= self.extras),
            )
            for rank, name in enumerate(names, 1)
        ]

    def assign(self, turn: int) -> tuple[Settings, None, dict]:
        schedule = self.schedule
        seed = self.seed(turn)
        n = len(self.names)
        settings = guided(schedule, seed, n)
        ranked = self.ranked(turn)
        batch, slot = divmod(turn - 1, 3)
        standard = (0, None)
        variant = training_start(2 * batch + max(0, slot - 1), 1, seed)
        jobs = []
        for i in [*range(n), *(n + k for k in ranked[: self.extras])]:
            name = self.names[i % n]
            extra = i >= n
            delay, mistake = standard if (slot == 0) != extra else variant
            trial = dict(delay=delay, mistake=mistake, extra=extra)
            # Keep short, unsuccessful trials from hiding the cost of the next successful attempt.
            expected = self.length(name) * schedule["simulations"] * 2
            cost = max(expected, max(self.costs[name], default=0))
            jobs.append((i, trial, cost))
        return settings, None, balance(jobs, schedule["roles"], schedule["streams"], schedule["rates"][0])

    def check(self, rows: list[dict], turn: int) -> None:
        config, _, tasks = self.assign(turn)
        wanted = {i: spec for group in tasks.values() for i, spec in group}
        if Counter(r["index"] for r in rows) != Counter(wanted.keys()):
            raise ValueError("Missing or repeated course in sweep")
        for r in rows:
            key = r["index"]
            if (
                r["interrupted"]
                or r["course"] != self.names[key % len(self.names)]
                or r["seed"] != config.seed + key
                or any(r[k] != v for k, v in wanted[key].items())
            ):
                raise ValueError("Incomplete or unexpected trial in sweep")
        for r in rows:
            name = r["course"]
            self.costs[name].append(r["used"])
            if r["result"] == "WIN":
                self.clears[name].append(r["frames"])
