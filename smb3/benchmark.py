"""Spend a remaining emulator budget testing a frozen policy, with no search or rewinds."""

from __future__ import annotations

import argparse
import random
from functools import partial
from pathlib import Path

from mario_single_env import FrameBudget
from mario_single_env import FrameLimit

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .collect import Start
from .evaluate import play
from .game import rom_path
from .metrics import scores
from .overworld import EXIT_LIMIT
from .pretrain import catalog
from .scenarios import HELD_OUT
from .scenarios import MISTAKES
from .scenarios import SHIFT

type Case = tuple[Path, Start, int, int | None, int]


def check(run: Run, cases: list[Case], total: int) -> list[dict]:
    if not cases:
        return []
    maximum = max(limit + delay + EXIT_LIMIT for _, _, delay, _, limit in cases)
    rows = []
    while len(rows) < len(cases):
        left = total - int(run.meter[0])
        if left <= 0:
            break
        # Reserve the full worst case before dispatching independent workers.
        if batch := left // maximum:
            rows.extend(run.map(play, cases[len(rows) : len(rows) + batch]))
        else:
            try:
                rows.append(FrameBudget(left).run(partial(play, *cases[len(rows)])))
            except FrameLimit:
                break
    return rows


def benchmark(run: Run, args: argparse.Namespace) -> None:
    with run.stage("Survey starts"):
        levels = FrameBudget(args.frames).run(partial(catalog, args.source))
    rng = random.Random(args.seed)
    tests = {
        "held_out": [(delay, None) for delay in HELD_OUT],
        "shifted": [(delay, None) for delay in SHIFT],
        "recovery": [(0, step) for step in MISTAKES],
    }
    summary = {}
    for name, conditions in tests.items():
        rows = []
        with run.stage(name):
            for delay, mistake in conditions:
                rng.shuffle(levels)
                cases = [(args.policy, s, delay, mistake, args.limit) for s in levels]
                results = check(run, cases, args.frames)
                rows.extend(results)
                print(f"{name} delay {delay} mistake {mistake}   {scores(results)['wins']}/{len(results)} clears")
                write_json(run.out / f"{name}.json", rows)
                if run.meter[0] >= args.frames:
                    break
        summary[name] = scores(rows)
        write_json(run.out / "summary.json", summary)
        if run.meter[0] >= args.frames:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=12000)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        benchmark(run, args)
    finally:
        run.close()


if __name__ == "__main__":
    main()
