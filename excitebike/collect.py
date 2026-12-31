"""One round of policy and value guided races, with an exact budget for live race frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import wait
from pathlib import Path

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .checkpoint import WEIGHTS
from .checkpoint import shared_actor
from .game import COURSES
from .game import rom_path
from .riding import DELAYS
from .riding import FULL_SEARCH
from .riding import Lookahead
from .riding import episode
from .search import SIMULATIONS

# Include every course. Revisit the three rival courses with no delayed pairs in the initial confirmation.
SCHEDULE = COURSES + (("B", 3), ("B", 4), ("B", 5))
STREAMS = 32


def assignment(seed: int, stream: int, turn: int) -> tuple[str, int, int, int]:
    block, offset = divmod(turn, len(SCHEDULE))
    rng = random.Random(f"{seed}/{stream}/{block}")
    order = list(SCHEDULE)
    rng.shuffle(order)
    mode, track = order[offset]
    rng = random.Random(f"{seed}/{stream}/{turn}/episode")
    return mode, track, rng.choice(DELAYS), rng.getrandbits(63)


def totals(rows: list[dict]) -> dict:
    counts = Counter()
    for r in rows:
        counts.update(r["outcomes"])
    summary = {
        key: sum(r[key] for r in rows)
        for key in (
            "frames",
            "roots",
            "rollouts",
            "decisions",
            "value_changes",
            "policy_changes",
            "explored",
            "forced",
            "first",
            "clean_first",
            "reward",
            "slowdowns",
            "crashes",
            "overheats",
            "cutoff",
        )
    }
    if summary["rollouts"] != summary["roots"] * SIMULATIONS or summary["rollouts"] != sum(counts.values()):
        raise RuntimeError("Missing tree visits")
    return dict(**summary, outcomes=dict(counts), completed=len(rows) - summary["cutoff"])


def quotas(budget: int) -> list[int]:
    return [budget // STREAMS + int(i < budget % STREAMS) for i in range(STREAMS)]


def race_args(seed: int, index: int, budget: int, rehearse: bool) -> tuple[int, str, int, int, int, int, bool]:
    turn, stream = divmod(index, STREAMS)
    mode, track, delay, rng = assignment(seed, stream, turn)
    standard = rehearse and index < 3 * len(COURSES)
    if standard:
        mode, track = COURSES[stream % len(COURSES)]
        delay = 0
    return index, mode, track, delay, rng, budget, standard


def prepare(
    model: Path, folder: Path, budget: int, seed: int, rehearse: bool, plan: Lookahead = FULL_SEARCH, pipeline: int = 0
) -> dict:
    if budget < 1:
        raise ValueError("Frame budget must be positive")
    for group in ("demos", "branches", "episodes"):
        (folder / group).mkdir(parents=True, exist_ok=True)
    identity = {p: hashlib.sha256((model / p).read_bytes()).hexdigest() for p in WEIGHTS}
    config = dict(budget=budget, seed=seed, streams=STREAMS, actor=identity)
    if pipeline:
        config["pipeline_episodes"] = pipeline
    if plan != FULL_SEARCH:
        config["search"] = dict(depth=plan.depth, deep_finals=list(plan.deep_finals))
    if rehearse:
        config["rehearsal_starts"] = 3 * len(COURSES)
    file = folder / "collection.json"
    if file.exists() and json.loads(file.read_text()) != config:
        raise ValueError("Incompatible collection")
    if not file.exists():
        if (folder / "collected.json").exists():
            raise ValueError("Missing collection identity")
        write_json(file, config)
    return config


def collect(
    run: Run,
    model: Path,
    folder: Path,
    budget: int,
    seed: int,
    *,
    rehearse: bool = False,
    plan: Lookahead = FULL_SEARCH,
    pipeline: int = 0,
    on_episode: Callable[[list[dict]], None] | None = None,
) -> dict:
    prepare(model, folder, budget, seed, rehearse, plan, pipeline)
    if (folder / "collected.json").exists():
        return json.loads((folder / "collected.json").read_text())
    started = run.elapsed
    initial, rendered = map(int, run.meter[:2])
    remaining = quotas(budget)
    pending = {}
    records = {}

    def add(stream: int, turn: int, rows: list[dict]) -> None:
        key = turn * STREAMS + stream
        used = sum(row["frames"] for row in rows)
        if not 0 < used <= remaining[stream] or any(row["index"] != key for row in rows):
            raise RuntimeError(f"Bad frame accounting for episode {key}")
        remaining[stream] -= used
        records[key] = rows
        if on_episode is not None:
            on_episode(rows)

    def submit(stream: int, turn: int) -> None:
        while remaining[stream]:
            key = turn * STREAMS + stream
            file = folder / "episodes" / f"{key:06}.json"
            if file.exists():
                rows = json.loads(file.read_text())
                if all((folder / part / r["file"]).is_file() for part in ("demos", "branches") for r in rows):
                    add(stream, turn, rows)
                    turn += 1
                    continue
            future = run.submit(episode, checkpoint, folder, *race_args(seed, key, remaining[stream], rehearse), plan)
            pending[future] = stream, turn, file
            break

    def snapshot() -> dict:
        rows = [r for key in sorted(records) for r in records[key]]
        stats = totals(rows)
        if stats["frames"] != budget - sum(remaining):
            raise RuntimeError("Inconsistent live frame count")
        write_json(
            folder / "progress.json",
            dict(
                **stats,
                elapsed=run.elapsed - started,
                native_frames=int(run.meter[0]) - initial,
                rendered=int(run.meter[1]) - rendered,
            ),
        )
        print(
            f"{stats['frames']:,}/{budget:,} live frames   {stats['first']}/{stats['completed']} firsts   "
            f"{stats['clean_first']} clean   {stats['rollouts']:,} simulations   {run.elapsed - started:.1f}s",
            flush=True,
        )
        if not pending:
            write_json(folder / "races.json", rows)
            if on_episode is not None:
                write_json(folder / "order.json", list(records))
            write_json(folder / "collected.json", stats)
        run.log()
        return stats

    with run.stage(f"{folder.name} self-play"), shared_actor(model) as checkpoint:
        for i in range(STREAMS):
            submit(i, 0)
        logged = 0
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                stream, turn, file = pending.pop(future)
                rows = future.result()
                add(stream, turn, rows)
                write_json(file, rows)
                submit(stream, turn + 1)
            if pending and (len(records) - logged >= 16 or len(records) == 1):
                snapshot()
                logged = len(records)
        if any(remaining):
            raise RuntimeError("Incomplete round")
        return snapshot()


def arguments(description: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--actor", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=10001)
    parser.add_argument("--workers", type=int, default=cores())
    return parser.parse_args()


def main() -> None:
    args = arguments(__doc__)
    args.out.mkdir(parents=True, exist_ok=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        collect(run, args.actor, args.out, args.frames, args.seed)
    finally:
        run.close()


if __name__ == "__main__":
    main()
