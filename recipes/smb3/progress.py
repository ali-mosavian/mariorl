"""Count physical work once. A sweep that crosses an update threshold finishes before the next policy."""

from __future__ import annotations


def budget(schedule: dict) -> int:
    return schedule["frames"] * schedule["rounds"]


def review_due(schedule: dict, before: int, after: int) -> bool:
    interval = schedule["frames"] * schedule["period"]
    return before // interval != after // interval or ("sweep" in schedule and after >= budget(schedule))


def check_frames(schedule: dict, frames: int) -> None:
    if frames <= 0 or ("sweep" not in schedule and frames != schedule["frames"]):
        raise ValueError("Mismatched batch budget")
