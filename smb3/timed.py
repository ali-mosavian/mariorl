"""Collect verified all-world MCTS trajectories continuously over a shared time window."""

from __future__ import annotations

import argparse
import json
import random
import socket
import time
from dataclasses import asdict
from pathlib import Path

from mario_single_env import FrameBudget

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .atlas import starts
from .collect import Start
from .episode import ReplayMismatch
from .game import Console
from .game import rom_path
from .scenarios import TEACHER_DELAYS
from .search import SIMULATIONS
from .survey import Settings
from .survey import attempt


def worker(
    levels: list[Start], slot: int, slots: int, settings: Settings, out: Path, begin: float, seconds: float
) -> dict:
    rng = random.Random(settings.seed + slot)
    order = list(levels)
    if not Console().env.jit_active:
        raise RuntimeError("The timed teacher needs a JIT-enabled build")
    stop = time.monotonic() + (begin - time.time()) + seconds
    ready = time.time()
    with (out / f"worker-{slot}.jsonl").open("w", buffering=1) as stream:
        time.sleep(max(0.0, begin - time.time()))
        started = time.time()
        budget = FrameBudget.timed(max(0.0, stop - time.monotonic()))
        turn = 0
        while time.monotonic() < stop:
            cycle, index = divmod(turn, len(order))
            if index == 0:
                rng.shuffle(order)
            key = slot + slots * turn
            delay = TEACHER_DELAYS[(slot + cycle) % len(TEACHER_DELAYS)]
            level = order[index]
            before, rendered = budget.used, budget.rendered
            try:
                row = attempt(level, key, delay, settings, out, budget)
            except ReplayMismatch as error:
                row = dict(
                    index=key,
                    course=level.course.name,
                    delay=delay,
                    seed=settings.seed + key,
                    used=budget.used - before,
                    rendered=budget.rendered - rendered,
                    rejected=str(error),
                )
            if row is None:
                break
            row["finished"] = time.time()
            stream.write(json.dumps(row) + "\n")
            turn += 1
            if row.get("interrupted"):
                break
    return dict(
        slot=slot, ready=ready, started=started, ended=time.time(), frames=budget.used, rendered=budget.rendered
    )


def save_episodes(out: Path) -> list[dict]:
    records = [json.loads(row) for path in out.glob("worker-*.jsonl") for row in path.read_text().splitlines()]
    records.sort(key=lambda row: row["index"])
    write_json(out / "episodes.json", [row for row in records if "rejected" not in row])
    return [row for row in records if "rejected" in row]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, required=True, help="Common UTC start in Unix seconds")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--slots", type=int)
    parser.add_argument("--seed", type=int, default=1000001)
    args = parser.parse_args()
    slots = args.slots or args.workers
    if args.seconds <= 0 or args.workers <= 0 or args.offset < 0 or args.offset + args.workers > slots:
        parser.error("Expected positive duration and a valid range of worker slots")
    args.out.mkdir(parents=True)
    (args.out / "traces").mkdir()
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        with run.stage("Map and course entry"):
            levels = starts()
            settings = Settings(args.seed, SIMULATIONS, 256, len(levels), navigate=True, limit=12000, detours=True)
            catalog = [dict(name=s.course.name, course=asdict(s.course), digest=s.digest) for s in levels]
            write_json(run.out / "catalog.json", catalog)
        setup = int(run.meter[0])
        config = dict(
            host=socket.gethostname(),
            start=args.start,
            seconds=args.seconds,
            slots=slots,
            offset=args.offset,
            workers=run.workers,
            setup=setup,
            settings=asdict(settings),
        )
        write_json(run.out / "window.json", config)
        with run.stage("Timed teacher"):
            reports = run.map(
                worker,
                [
                    (levels, i, slots, settings, run.out, args.start, args.seconds)
                    for i in range(args.offset, args.offset + run.workers)
                ],
            )
        frames = int(run.meter[0]) - setup
        rendered = int(run.meter[1])
        if frames != sum(r["frames"] for r in reports) or rendered != sum(r["rendered"] for r in reports):
            raise RuntimeError("Worker and host counters disagree")
        rejected = save_episodes(run.out)
        write_json(
            run.out / "window.json",
            dict(
                **config,
                reports=reports,
                frames=frames,
                rendered=rendered,
                fps=frames / args.seconds,
                rejected=rejected,
            ),
        )
        if rejected:
            print(f"Excluded {len(rejected)} divergent replays. See window.json for seeds and frame counts.")
        print(f"{frames:,} emulator frames in {args.seconds:g}s, {frames / args.seconds:,.0f} frames/s")
    finally:
        run.close()


if __name__ == "__main__":
    main()
