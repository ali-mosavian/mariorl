"""Controller interventions and disjoint schedules for policy improvement."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import LEVELS

type Level = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Trial:
    level: Level
    delay: int
    at: int = -1
    button: int = -1
    relative: bool = False

    def __post_init__(self) -> None:
        if self.level not in LEVELS or self.delay < 0:
            raise ValueError(f"Invalid start {self}")
        if (self.at, self.button) == (-1, -1) and not self.relative:
            return
        if self.at < 0 or not int(self.relative) <= self.button < len(BUTTONS):
            raise ValueError(f"Invalid intervention {self}")

    def execute(self, action: int) -> int:
        return (action + self.button) % len(BUTTONS) if self.relative else self.button

    @property
    def name(self) -> str:
        return "%d-%d-%04d-%04d-%d" % (*self.level, self.delay, self.at, self.button)


def seed_for(seed: int, *parts: object) -> int:
    text = "/".join(map(str, (seed, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def explore(levels: list[Level], delays: list[int], per_level: int, seed: int, round_id: int) -> list[Trial]:
    # The offset is sampled before the game. It always changes the actual control at the chosen decision.
    jobs = []
    for level in levels:
        rng = random.Random(seed_for(seed, "explore", round_id, *level))
        seen = set()
        for i in range(per_level):
            low, high = ((8, 104), (104, 190), (190, 310))[(i + round_id) % 3]
            while True:
                job = Trial(level, rng.choice(delays), rng.randrange(low, high), rng.randrange(1, len(BUTTONS)), True)
                if job not in seen:
                    break
            jobs.append(job)
            seen.add(job)
    return jobs


def probe(levels: list[Level], delays: list[int], seed: int, *, late: bool = False) -> list[Trial]:
    jobs = []
    for level in levels:
        for i, delay in enumerate(delays):
            rng = random.Random(seed_for(seed, "late" if late else "probe", *level, delay))
            low, high = (165, 300) if late else ((10, 108) if i % 2 == 0 else (109, 240))
            jobs.append(Trial(level, delay, rng.randrange(low, high), rng.randrange(len(BUTTONS))))
    return jobs


def read_schedule(path: Path) -> list[Trial]:
    jobs = []
    for name, (at, button) in json.loads(path.read_text()).items():
        w, s, d = map(int, name.split("-"))
        jobs.append(Trial((w, s), d, at, button))
    return jobs


def schedule(jobs: list[Trial]) -> dict[str, list[int]]:
    if any(t.relative for t in jobs):
        raise ValueError("Evaluation uses a precommitted absolute button")
    plan = {"%d-%d-%d" % (*t.level, t.delay): [t.at, t.button] for t in jobs}
    if len(plan) != len(jobs):
        raise ValueError("Repeated level and timing")
    return plan
