"""Greedy rendered play from saved starts and from power-on. No search calls."""

from __future__ import annotations

import argparse
from pathlib import Path

from mario_rl.outcomes import Result
from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .collect import Start
from .episode import LIMIT
from .game import FRAME_SKIP
from .game import Console
from .game import Signal
from .game import rom_path
from .metrics import scores
from .observation import observe
from .overworld import Course
from .overworld import boot
from .overworld import enter
from .overworld import finish
from .policy import Actor
from .policy import actor
from .scenarios import CHECK
from .scenarios import HELD_OUT
from .scenarios import MISTAKES
from .scenarios import SHIFT
from .scenarios import TRAIN_DELAYS
from .scenarios import TRAIN_MISTAKES
from .scenarios import perturb
from .teacher import starts


def greedy(
    game: Console, course: Course, policy: Actor, *, delay: int = 0, mistake: int | None = None, limit: int = LIMIT
) -> dict:
    game.hold(0, delay)
    previous = frames = 0
    changed = False
    for decision in range(limit // FRAME_SKIP):
        if game.signal():
            break
        pad = policy.action(observe(game, previous))
        if decision == mistake:
            pad = perturb(pad)
            changed = True
        frames += game.hold(pad, FRAME_SKIP)
        previous = pad
    death = game.signal() == Signal.DEATH
    won, extra = finish(game, course)
    result = Result.WIN if won else Result.DEATH if death else Result.CUTOFF
    return dict(
        course=course.name,
        delay=delay,
        frames=frames,
        result=result.name,
        transition=len(extra),
        mistake=mistake,
        changed=changed,
    )


def play(path: Path, start: Start, delay: int, mistake: int | None, limit: int = LIMIT) -> dict:
    game = Console(render=True)
    game.load(start.state)
    return greedy(game, start.course, actor(path), delay=delay, mistake=mistake, limit=limit)


def continuous(path: Path) -> dict:
    policy = actor(path)
    game = Console(render=True)
    frames = len(boot(game))
    world = game.world
    rows = []
    while game.world == world:
        course, inputs = enter(game)
        row = greedy(game, course, policy)
        rows.append(row)
        frames += len(inputs) + row["frames"] + row["transition"]
        if row["result"] != Result.WIN.name:
            break
    return dict(completed=game.world == world + 1, reached=game.world, frames=frames, courses=rows)


def evaluate(
    run: Run, path: Path, levels: list[Start], folder: Path, *, blind: bool = False, development: bool = False
) -> dict:
    checks = {"practice": [(delay, None) for delay in CHECK]}
    if development:
        checks.update(
            additional=[(delay, None) for delay in TRAIN_DELAYS if delay not in CHECK],
            correction=[(0, step) for step in TRAIN_MISTAKES[::10]],
        )
    if blind:
        checks.update(
            held_out=[(delay, None) for delay in HELD_OUT],
            shifted=[(delay, None) for delay in SHIFT],
            recovery=[(0, step) for step in MISTAKES],
        )
    result = {}
    campaign = run.submit(continuous, path)
    for name, conditions in checks.items():
        rows = run.map(play, [(path, start, delay, mistake) for start in levels for delay, mistake in conditions])
        stats = scores(rows)
        result[name] = stats.get("recovery", stats)
        write_json(folder / f"{name}.json", rows)
        print(f"{name}   {result[name]['wins']}/{result[name]['trials']} greedy clears", flush=True)
    result["campaign"] = campaign.result()
    write_json(folder / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--source", type=Path, help="Omit to play only the uninterrupted campaign")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        if args.source is None:
            campaign = continuous(args.policy)
            write_json(args.out / "campaign.json", campaign)
        else:
            campaign = evaluate(run, args.policy, starts(args.source), args.out, blind=True)["campaign"]
        for row in campaign["courses"]:
            print(f"{row['course']}   {row['result']}   {row['frames']:,} frames")
        print(f"Reached World {campaign['reached']} in {campaign['frames']:,} frames from power-on")
    finally:
        run.close()


if __name__ == "__main__":
    main()
