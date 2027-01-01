"""Repeat a timed teacher with per-stream physical frame counts and deterministic ordering."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from episodes import compact
from mario_single_env import FrameBudget

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.game import Console
from smb3.game import rom_path
from smb3.scenarios import TEACHER_DELAYS
from smb3.survey import Settings
from smb3.survey import attempt


def stream(levels: list[Start], settings: Settings, slot: int, slots: int, frames: int, out: Path) -> list[dict]:
    if not Console().env.jit_active:
        raise RuntimeError("The fixed-frame teacher needs the JIT")
    budget = FrameBudget(frames)
    rng = random.Random(settings.seed + slot)
    order = list(levels)
    rows = []
    while budget.used < frames:
        cycle, index = divmod(len(rows), len(order))
        if not index:
            rng.shuffle(order)
        key = slot + slots * len(rows)
        delay = TEACHER_DELAYS[(slot + cycle) % len(TEACHER_DELAYS)]
        row = attempt(order[index], key, delay, settings, out, budget)
        if row is None:
            break
        rows.append(row)
        if row["interrupted"]:
            break
    if budget.used != frames:
        raise ValueError(f"Stream {slot} used {budget.used} of {frames} frames")
    write_json(out / f"stream-{slot}.json", rows)
    print(f"Stream {slot} completed {frames:,} frames, {len(rows)} trials", flush=True)
    return rows


def finalize(out: Path, catalog: list[dict], streams: list[list[dict]], plan: dict) -> None:
    rows = [r for group in streams for r in group]
    compact(out, rows)
    wins = Counter(row["course"] for row in rows if row["result"] == "WIN")
    write_json(out / "episodes.json", rows)
    write_json(
        out / "summary.json",
        dict(
            frames=sum(plan["frames"]),
            rendered=sum(r["rendered"] for r in rows),
            visits=sum(r["visits"] for r in rows),
            wins=sum(wins.values()),
            clears={s["name"]: wins[s["name"]] for s in catalog},
            plans=[plan],
        ),
    )
    print(f"{sum(wins.values()):,} wins in {len(rows):,} trials, {len(wins)}/{len(catalog)} courses")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--streams", nargs=2, type=int, metavar=("FIRST", "STOP"))
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    frames = plan["frames"]
    first, stop = args.streams or (0, len(frames))
    if not 0 <= first < stop <= len(frames):
        parser.error("Choose an existing range of streams")
    settings = Settings(**plan["settings"])
    (args.out / "traces").mkdir(parents=True)
    write_json(args.out / "budget.json", dict(plan=plan, streams=[first, stop]))
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        with run.stage("Course entry"):
            levels = starts()
            if settings.courses != len(levels):
                raise ValueError("Unexpected course count")
            write_json(
                args.out / "catalog.json",
                [dict(name=s.course.name, course=asdict(s.course), digest=s.digest) for s in levels],
            )
        setup = int(run.meter[0])
        with run.stage("Imitation search"):
            tasks = [(levels, settings, i, len(frames), frames[i], args.out) for i in range(first, stop)]
            rows = run.map(stream, tasks)
            if int(run.meter[0]) - setup != sum(frames[first:stop]):
                raise RuntimeError("Search and emulator counters disagree")
            if not args.streams:
                finalize(args.out, json.loads((args.out / "catalog.json").read_text()), rows, plan)
    finally:
        run.close()


if __name__ == "__main__":
    main()
