"""Collect all-world teacher or guided first-life trials with a shared physical-frame budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
from concurrent.futures import as_completed
from dataclasses import asdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from mario_single_env import FrameBudget
from mario_single_env import FrameLimit

from mario_rl.outcomes import Result
from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .atlas import starts
from .collect import Start
from .collect import Trial
from .collect import collect
from .collect import package
from .episode import LIMIT
from .game import Console
from .game import rom_path
from .navigation import Navigator
from .policy import actor
from .scenarios import CHECK
from .scenarios import training_start
from .search import SIMULATIONS
from .search import Guide
from .traces import Trace


@dataclass(frozen=True, slots=True)
class Settings:
    seed: int
    simulations: int
    plans: int
    courses: int
    navigate: bool = False
    limit: int = LIMIT
    detours: bool = False
    time_bonus: float = 0.0
    standard_first: bool = False


def partition(total: int, weights: list[int], shares: list[int]) -> list[list[tuple[int, int]]]:
    scale = sum(weights)
    if not shares or min(shares) < 1 or scale <= 0 or min(weights) < 0 or total < scale:
        raise ValueError("Invalid host shares, course weights or frame budget")
    # Interleave hosts across the map instead of giving one host all the late worlds.
    order = sorted(((i + 0.5) / share, host) for host, share in enumerate(shares) for i in range(share))
    parts: list[list[tuple[int, int]]] = [[] for _ in shares]
    carry = turn = 0
    for course, weight in enumerate(weights):
        if not weight:
            continue
        allowance, carry = divmod(total * weight + carry, scale)
        _, host = order[turn % len(order)]
        parts[host].append((course, allowance))
        turn += 1
    return parts


def attempt(
    start: Start,
    key: int,
    delay: int,
    settings: Settings,
    out: Path,
    budget: FrameBudget,
    opening: bytes = b"",
    *,
    guide: Guide | None = None,
    mistake: int | None = None,
) -> dict | None:
    trial = Trial(key, settings.seed + key, delay, settings.limit, settings.simulations, mistake, settings.time_bonus)
    trace = Trace()
    before, rendered = budget.used, budget.rendered
    interrupted = False
    try:
        task = partial(
            collect,
            start,
            trial,
            guide,
            teacher_plans=settings.plans if guide is None else 0,
            trace=trace,
            navigator=Navigator(detours=settings.detours) if settings.navigate else None,
            opening=opening,
        )
        row, data = budget.run(task)
    except FrameLimit:
        if not trace.visits:
            return None
        trace.truncate()
        interrupted = True
        row, data = package(start, trial, trace, Result.CUTOFF, b"", 0)
        # A partial play has no verified live inputs, even if the worker reached the forced action.
        row["changed"] = False
    row.update(interrupted=interrupted, used=budget.used - before, rendered=budget.rendered - rendered)
    (out / "traces" / f"{key}.z").write_bytes(data)
    return row


def sample(
    start: Start,
    index: int,
    frames: int,
    settings: Settings,
    out: Path,
    opening: bytes = b"",
    checkpoint: Path | None = None,
) -> dict:
    budget = FrameBudget(frames)
    guide = actor(checkpoint) if checkpoint else None
    rows = []
    solved = False
    variation = 0
    while budget.used < frames:
        key = index + len(rows) * settings.courses
        if guide is None:
            delay, mistake = CHECK[variation % len(CHECK)], None
        elif settings.standard_first and not rows:
            delay, mistake = 0, None
        else:
            delay, mistake = training_start(
                len(rows) - int(settings.standard_first), settings.seed, settings.seed + key
            )
        row = attempt(
            start, key, delay, settings, out, budget, opening if not rows else b"", guide=guide, mistake=mistake
        )
        if row is None:
            break
        rows.append(row)
        solved |= row["result"] == Result.WIN.name
        if solved:
            variation += 1
    return dict(course=start.course.name, used=budget.used, rendered=budget.rendered, rows=rows)


def survey(run: Run, args: argparse.Namespace) -> None:
    with run.stage("Map and course entry"):
        game = Console()
        if not game.env.jit_active:
            raise RuntimeError("The distributed teacher requires a JIT-enabled build")
        levels = starts()
        catalog = [dict(name=s.course.name, course=asdict(s.course), digest=s.digest) for s in levels]
        write_json(run.out / "catalog.json", catalog)
    setup = int(run.meter[0])
    weights = json.loads(args.weights.read_text()) if args.weights else {s.course.name: 1 for s in levels}
    if set(weights) != {s.course.name for s in levels} or not all(type(w) is int for w in weights.values()):
        raise ValueError("Expected integer weights for this catalog")
    shares = args.shares
    parts = partition(args.frames - setup * len(shares), [weights[s.course.name] for s in levels], shares)
    settings = Settings(
        args.seed,
        args.simulations,
        0 if args.actor else args.plans,
        len(levels),
        args.navigate or args.detours,
        args.limit,
        args.detours,
        args.time_bonus,
    )
    openings = json.loads(args.openings.read_text()) if args.openings else {}
    plan = dict(frames=args.frames, setup=setup, weights=weights, shares=shares, settings=asdict(settings))
    if args.actor:
        plan["actor_sha256"] = hashlib.sha256(args.actor.read_bytes()).hexdigest()
    plan["openings"] = openings
    write_json(run.out / "plan.json", plan)
    (run.out / "traces").mkdir()
    rows = []
    jobs = {}
    tasks = parts[args.shard]
    print(f"JIT active, part {args.shard + 1}/{len(shares)}, {len(tasks)} courses on {run.workers} workers")
    with run.stage("MCTS and rendered verification"):
        pending = [
            run.submit(
                sample,
                levels[i],
                i,
                n,
                settings,
                run.out,
                bytes.fromhex(openings.get(levels[i].course.name, "")),
                args.actor,
            )
            for i, n in tasks
        ]
        for future in as_completed(pending):
            result = future.result()
            trials = result.pop("rows")
            name = result["course"]
            jobs[name] = result
            rows.extend(trials)
            wins = sum(r["result"] == Result.WIN.name for r in trials)
            print(f"{len(jobs)}/{len(tasks)}   {name}   {wins} verified clears   {int(run.meter[0]):,} frames")
            write_json(run.out / "episodes.json", sorted(rows, key=lambda row: row["index"]))
    if setup + sum(n for _, n in tasks) != int(run.meter[0]) or sum(j["rendered"] for j in jobs.values()) != int(
        run.meter[1]
    ):
        raise RuntimeError("Task limits and measured host frames disagree")
    write_json(run.out / "shard.json", dict(host=socket.gethostname(), shard=args.shard, jobs=jobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True, help="Global total including startup and verification")
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--shares", type=int, nargs="+", default=[1])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--time-bonus", type=float, default=0.0, help="Reward for each remaining clock tick on a verified self-play win"
    )
    parser.add_argument("--actor", type=Path, help="Frozen policy and value model for first-life self-play")
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--limit", type=int, default=LIMIT, help="Maximum live frames per attempted route")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulations", type=int, default=SIMULATIONS)
    parser.add_argument("--plans", type=int, default=256)
    parser.add_argument("--navigate", action="store_true", help="Explore locally and target map entrances")
    parser.add_argument("--detours", action="store_true", help="Guide navigation around walls with a distance field")
    args = parser.parse_args()
    if args.time_bonus and (not args.actor or args.time_bonus < 0):
        parser.error("--time-bonus needs a positive rate and --actor")
    if args.actor and (args.openings or args.navigate or args.detours):
        parser.error("Self-play cannot use teacher openings or navigation")
    if not 0 <= args.shard < len(args.shares) or min(args.workers, args.simulations, args.plans, args.limit) <= 0:
        parser.error("Expected a valid shard and positive workers, simulations and plans")
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        survey(run, args)
    finally:
        run.close()


if __name__ == "__main__":
    main()
