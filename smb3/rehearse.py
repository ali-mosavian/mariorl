"""Rebuild supervision from recorded self-play and repeat only the final rehearsal."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mario_rl.runtime import Run
from mario_rl.runtime import write_json

from .game import rom_path
from .history import History
from .targets import Experts
from .targets import demonstrations
from .teacher import starts
from .train import experiment_args
from .train import fit


def repeat(run: Run, args: argparse.Namespace) -> None:
    config = json.loads((args.run / "config.json").read_text())
    index = config["rounds"] if args.round is None else args.round
    if not 1 <= index <= config["rounds"]:
        raise ValueError("Round outside the recorded run")
    folder = args.run / f"R{index}"
    with run.stage("Verified inputs"):
        levels = starts(args.source)
        fixed = Experts.load(args.actor)
        for i in range(1, index):
            fixed = Experts.merge(fixed, demonstrations(args.run / f"R{i}", run.workers))
    history = History(run.out)
    last_pass = f"pass-{config['passes']}"
    original = folder / ("rehearsed.pt" if config["rehearsal"] else f"{last_pass}.pt")
    previous = run.out / "original.pt"
    shutil.copyfile(original, previous)
    baseline = json.loads((folder / original.stem / "summary.json").read_text())
    history.evaluate("Original", previous, baseline)
    candidate, _ = fit(
        run,
        history,
        levels,
        folder,
        run.out,
        device=args.device,
        seed=config["seed"] + (index - 1) * config["frames"],
        passes=0,
        rehearsal=args.rehearsal if args.rehearsal is not None else config["rehearsal"],
        label=f"R{index}",
        source=folder / f"{last_pass}.pt",
        fixed=fixed,
    )
    write_json(run.out / "summary.json", dict(round=index, candidate=candidate.name, selected=history.best().name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    experiment_args(parser)
    parser.set_defaults(rehearsal=None)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        repeat(run, args)
    finally:
        run.close()


if __name__ == "__main__":
    main()
