"""Imitate a merged survey with one network. Select using zero-delay greedy play only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mario_rl.runtime import Run
from mario_rl.runtime import write_json

from .atlas import starts
from .collect import Start
from .evaluate import play
from .game import rom_path
from .history import History
from .metrics import scores
from .train import fit
from .train import training_args


def catalog(source: Path) -> list[Start]:
    levels = starts()
    saved = json.loads((source / "catalog.json").read_text())
    if [(s.course.name, s.digest) for s in levels] != [(c["name"], c["digest"]) for c in saved]:
        raise ValueError("Course starts differ from the survey")
    return levels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    training_args(parser, 4)
    parser.add_argument("--limit", type=int, default=12000)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        with run.stage("Survey starts"):
            levels = catalog(args.source)

        def validate(path: Path, folder: Path) -> dict:
            rows = run.map(play, [(path, start, 0, None, args.limit) for start in levels])
            result = scores(rows)
            print(f"{path.stem}   {result['wins']}/{len(rows)} greedy clears   {int(run.meter[0]):,} frames")
            write_json(folder / "practice.json", rows)
            run.log()
            return dict(practice=result)

        write_json(run.out / "config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
        fit(
            run,
            History(run.out, title="SMB3  /  Worlds 1–8"),
            levels,
            args.source,
            run.out,
            device=args.device,
            seed=args.seed,
            passes=args.passes,
            rehearsal=args.rehearsal,
            label="Teacher",
            validation=validate,
        )
    finally:
        run.close()


if __name__ == "__main__":
    main()
