"""Course clock and bounded value targets for a verified time bonus."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mario_rl.outcomes import Result


def timer(ram: memoryview) -> int:
    hundreds, tens, units = ram[0x5EE:0x5F1]
    if max(hundreds, tens, units) > 9:
        raise ValueError("Invalid course timer digits")
    return hundreds * 100 + tens * 10 + units


def finish_time(ram: memoryview, previous: int | None) -> int | None:
    # Bit 7 alone can stay set throughout combat while the timer still runs.
    # The low bits mark a clear before the score countdown consumes the clock.
    if not (ram[0x5F3] & 0x7F or ram[0x14]):
        return None
    return timer(ram) if previous is None else previous


@dataclass(slots=True)
class TimeBonus:
    initial: int
    rate: float
    stopped: int | None = None

    def __post_init__(self) -> None:
        if self.initial <= 0 or not math.isfinite(self.rate) or self.rate <= 0:
            raise ValueError("Expected a positive timer and time bonus")

    def observe(self, ram: memoryview) -> None:
        self.stopped = finish_time(ram, self.stopped)

    def reward(self, result: Result, remaining: int | None) -> float:
        if result == Result.WIN:
            if remaining is None or not 0 <= remaining <= self.initial:
                raise ValueError("Missing or invalid finish time")
            return 1.0 + self.rate * remaining
        return -1.0 if result == Result.DEATH else 0.0

    def target(self, result: Result, score: float, remaining: int | None) -> float:
        scale = 1 + self.rate * self.initial
        if result == Result.WIN:
            return self.reward(result, remaining) / scale
        return score / scale if score > 0 else score

    def report(self, result: Result) -> dict:
        left = self.stopped if result == Result.WIN else None
        return dict(
            start_time=self.initial,
            time_left=left,
            time_bonus=self.rate * (left or 0),
            reward=self.reward(result, left),
        )
