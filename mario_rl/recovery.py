"""Force one recorded button choice and measure unaided recovery in the rendered emulator."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from .evaluate import CAP
from .evaluate import model
from .evaluate import play
from .game import BUTTONS
from .game import LEVELS
from .game import Level
from .game import start
from .runtime import Run
from .runtime import cores
from .runtime import write_json


def load_plan(path: Path) -> dict[Level, dict[int, tuple[int, int]]]:
    plans = {level: {} for level in LEVELS}
    with path.open() as f:
        for record in csv.DictReader(f):
            world, stage, d, t, a = (int(record[k]) for k in ("world", "level", "delay", "decision", "button"))
            if (
                (world, stage) not in plans
                or d in plans[world, stage]
                or d < 0
                or t not in range(CAP)
                or a not in range(len(BUTTONS))
            ):
                raise ValueError(f"Invalid or duplicate forced input {record}")
            plans[world, stage][d] = (t, a)
    if not all(plans.values()):
        raise ValueError("Missing recovery trials")
    return plans


def trial(checkpoint: Path, level: Level, plan: dict[int, tuple[int, int]]) -> list[dict]:
    return play(
        model(checkpoint), [start(level) for _ in plan], level, tuple(plan), True, mistakes=tuple(plan.values())
    )


def summary(rows: list[dict]) -> dict:
    changed = [r for r in rows if r["intended"] is not None and r["intended"] != r["button"]]
    return dict(
        scheduled=len(rows),
        unreached=sum(r["intended"] is None for r in rows),
        unchanged=sum(r["intended"] == r["button"] for r in rows),
        mistakes=len(changed),
        recovered=sum(r["clear"] for r in changed),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("tests/mistakes.csv"))
    parser.add_argument("--workers", type=int, default=cores())
    args = parser.parse_args()
    plans = load_plan(args.plan)
    run = Run(args.out, args.workers)
    try:
        with run.stage("One forced input per start"):
            groups = run.map(trial, [(args.checkpoint, lv, plans[lv]) for lv in LEVELS])
            rows = [row for group in groups for row in group]
            stats = summary(rows)
            print(stats, flush=True)
            stats["levels"] = {f"{world}-{stage}": summary(g) for (world, stage), g in zip(LEVELS, groups, strict=True)}
            stats["checkpoint_sha256"] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
            stats["plan_sha256"] = hashlib.sha256(args.plan.read_bytes()).hexdigest()
            write_json(args.out / "starts.json", rows)
            write_json(args.out / "summary.json", stats)
    finally:
        run.close()


if __name__ == "__main__":
    main()
