"""Generate independent MCTS attempts from the same first-life opening."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from mario_single_env import FrameBudget

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .game import Match
from .game import Opening
from .game import opening
from .game import rom_path
from .game import verify
from .search import Settings
from .search import archive
from .search import play


def attempt(initial: Opening, settings: Settings, out: Path, seed: int, delay: int) -> dict:
    match = Match.restore(initial)
    budget = FrameBudget(2**63 - 1)

    def simulate() -> dict:
        for _ in range(delay):
            match.send(0)
        trees = play(match, settings, seed)
        verify(initial, match)
        archive(out / f"{seed}.npz", match, trees)
        return dict(
            match.summary(),
            seed=seed,
            delay=delay,
            simulations=sum(len(t.leaves) for t in trees),
            branches=sum(len(t.links) for t in trees),
        )

    row = budget.run(simulate)
    row["used"] = budget.used
    if budget.rendered != len(match.inputs):
        raise RuntimeError("Missing replay frames")
    write_json(out / f"{seed}.json", row)
    print(row, flush=True)
    return row


def batch(
    out: Path, prefix: Path | None, settings: Settings, workers: int, seed: int, attempts: int, first: int = 0
) -> None:
    out.mkdir(parents=True)
    run = Run(out, workers, rom_path, monitor=True)
    try:
        with run.stage("From power-on"):
            initial = opening(prefix)
        (out / "opening.bin").write_bytes(initial.inputs)
        config = dict(settings=asdict(settings), seed=seed, first=first, attempts=attempts)
        write_json(out / "config.json", config)
        with run.stage("Search and replay"):
            jobs = [(initial, settings, out, seed + i, 2 * (i % 16)) for i in range(first, first + attempts)]
            rows = run.map(attempt, jobs)
        wins = sum(r["result"] == "WON" for r in rows)
        frames = int(run.meter[0])
        if frames != len(initial.inputs) + sum(r["used"] for r in rows):
            raise RuntimeError("Worker frame count mismatch")
        write_json(out / "episodes.json", rows)
        print(f"{wins}/{len(rows)} wins, {frames:,} frames, {frames / run.elapsed:,.0f} fps")
    finally:
        run.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", type=Path)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--commit", type=int, default=3)
    args = parser.parse_args()
    if args.attempts < 1 or args.first < 0 or not 1 <= args.commit <= args.depth:
        parser.error("Choose positive attempts and a commit within the search depth")
    settings = Settings(args.simulations, args.depth, args.commit)
    batch(args.out, args.prefix, settings, args.workers, args.seed, args.attempts, args.first)


if __name__ == "__main__":
    main()
