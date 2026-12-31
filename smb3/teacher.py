"""Discover a continuous, one-life campaign using real controller inputs from power-on."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from mario_rl.outcomes import Result
from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .collect import Start
from .collect import Trial
from .collect import buttons
from .collect import collect
from .game import Console
from .game import rom_path
from .overworld import Course
from .overworld import boot
from .overworld import enter
from .overworld import finish
from .scenarios import TEACHER_DELAYS
from .traces import Archive


def demonstrate(start: Start, trial: Trial, folder: Path, plans: int) -> dict:
    row, data = collect(start, trial, None, teacher_plans=plans)
    (folder / f"{trial.index}.z").write_bytes(data)
    return row


def attempts(run: Run, start: Start, count: int, index: int, seed: int) -> list[dict]:
    folder = run.out / "traces"
    trials = []
    for retry in range(3):
        work = []
        for i in range(count):
            key = index + len(trials) + i
            trial = Trial(key, seed + key, TEACHER_DELAYS[i % len(TEACHER_DELAYS)])
            work.append((start, trial, folder, 384 << retry))
        trials.extend(run.map(demonstrate, work))
        wins = [row for row in trials if row["result"] == Result.WIN.name]
        print(f"{start.course.name}   {len(wins)}/{len(trials)} verified clears", flush=True)
        if wins:
            best = min(wins, key=lambda row: (row["delay"], row["frames"], row["index"]))
            best["campaign"] = True
            return trials
    write_json(run.out / "failed.json", trials)
    raise RuntimeError(f"No verified clear of {start.course.name}")


def campaign(run: Run, count: int, seed: int) -> None:
    game = Console(render=True)
    tape = bytearray(boot(game))
    world = game.world
    catalog = []
    trials = []
    folder = run.out / "traces"
    folder.mkdir()
    while game.world == world:
        course, path = enter(game)
        tape.extend(path)
        start = Start(course, game.save().tobytes())
        if any(c["name"] == course.name for c in catalog):
            raise RuntimeError(f"Entered {course.name} twice")
        with run.stage(course.name):
            rows = attempts(run, start, count, len(trials), seed)
            trials.extend(rows)
            best = next(row for row in rows if row.get("campaign"))
            demo = Archive.unpack((folder / f"{best['index']}.z").read_bytes())
            controls = bytes(best["delay"]) + buttons(demo.live)
            offset = len(tape)
            game.replay(controls)
            won, extra = finish(game, course)
            if not won:
                raise RuntimeError(f"Campaign diverged at {course.name}")
            tape.extend(controls + extra)
            catalog.append(dict(name=course.name, course=asdict(course), offset=offset, digest=start.digest))
            write_json(run.out / "episodes.json", trials)
            write_json(run.out / "catalog.json", catalog)
            (run.out / "campaign.bin").write_bytes(tape)
    print(f"Reached World {game.world} in {len(tape):,} frames from power-on", flush=True)


def starts(folder: Path) -> list[Start]:
    tape = (folder / "campaign.bin").read_bytes()
    catalog = json.loads((folder / "catalog.json").read_text())
    game = Console()
    offset = 0
    result = []
    for row in catalog:
        game.replay(tape[offset : row["offset"]])
        offset = row["offset"]
        course = row["course"]
        course["cell"] = tuple(course["cell"])
        start = Start(Course(**course), game.save().tobytes())
        if start.digest != row["digest"]:
            raise RuntimeError(f"Power-on replay diverged at {start.course.name}")
        result.append(start)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.attempts <= 0 or args.workers <= 0:
        parser.error("Expected positive workers and attempts")
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        campaign(run, args.attempts, args.seed)
        with run.stage("headless validation"):
            starts(run.out)
    finally:
        run.close()


if __name__ == "__main__":
    main()
