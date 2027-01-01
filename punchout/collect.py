"""Rebuild the teacher set from power-on without any saved demonstrations."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from mario_rl.runtime import cores

from .game import BOUTS
from .search import Settings
from .series import campaign
from .series import episodes
from .teacher import batch


def schedule(opponent: int) -> Iterator[tuple[int, int, Settings]]:
    seed = 110001 + 10000 * opponent
    if opponent <= 3:
        yield seed, 48, Settings(32, 7, 3)
    # The short search lost every attempt on the fourth opponent. Retain those branches.
    if opponent == 3:
        yield seed + 1000, 20, Settings(32, 15, 4)
    if opponent > 3:
        yield seed, 36, Settings(32, 15, 4)


def collect(out: Path, workers: int) -> None:
    out.mkdir(parents=True)
    prefix = None
    folders = []
    for opponent in range(BOUTS):
        for seed, attempts, settings in schedule(opponent):
            folder = out / f"search-{seed}"
            batch(folder, prefix, settings, min(workers, attempts), seed, attempts)
            folders.append(folder)
        route, controls = campaign(episodes(folders))
        if len(route) != opponent + 1:
            raise RuntimeError(f"Unexpected opponent after bout {opponent}")
        prefix = out / f"bout-{opponent:02d}.pads"
        prefix.write_bytes(controls)
        print(f"Verified {opponent + 1}/{BOUTS} bouts, {len(controls):,} frames from power-on", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose at least one worker")
    collect(args.out, args.workers)


if __name__ == "__main__":
    main()
