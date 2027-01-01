"""Fit one SMB3 network to verified campaign inputs and all search branches."""

from __future__ import annotations

import argparse
import shutil
from collections.abc import Callable
from pathlib import Path

import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores

from .collect import Start
from .evaluate import evaluate
from .game import rom_path
from .history import History
from .learn import REHEARSAL
from .learn import train
from .targets import Experts
from .targets import prepare
from .teacher import starts


def experiment_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=Path, required=True, help="Verified teacher directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--rehearsal", type=int, default=REHEARSAL)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def training_args(parser: argparse.ArgumentParser, passes: int) -> None:
    experiment_args(parser)
    parser.add_argument("--passes", type=int, default=passes)
    parser.add_argument("--seed", type=int, default=42)


def fit(
    run: Run,
    history: History,
    levels: list[Start],
    traces: Path,
    folder: Path,
    *,
    device: str,
    seed: int,
    passes: int,
    rehearsal: int,
    label: str,
    source: Path | None = None,
    fixed: Experts | None = None,
    validation: Callable[[Path, Path], dict] | None = None,
) -> tuple[Path, Experts]:
    with run.stage(f"{label} targets"):
        data, experts = prepare(traces, run.workers, fixed)
        print(
            f"{int(data.counts.sum()):,} visits, {len(data.step):,} branch decisions, "
            f"{len(experts.steps):,} expert states",
            flush=True,
        )

    def report(path: Path, row: dict) -> None:
        destination = folder / path.stem
        result = (
            validation(path, destination)
            if validation
            else evaluate(run, path, levels, destination, development=source is not None)
        )
        name = "rehearsal" if row["epoch"] == "rehearsal" else f"pass {row['epoch']}"
        history.evaluate(f"{label} {name}", path, result)
        if campaign := result.get("campaign"):
            print(
                f"From power-on   {len(campaign['courses'])} played   reached World {campaign['reached']}", flush=True
            )

    with run.stage(f"{label} training and validation"):
        latest = train(
            folder,
            source,
            data,
            experts,
            device=torch.device(device),
            seed=seed,
            passes=passes,
            rehearsal=rehearsal,
            report=report,
        )
        experts.save(folder)
        shutil.copyfile(history.best(), run.out / "policy.pt")
    return latest, experts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    training_args(parser, 4)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        with run.stage("Power-on validation"):
            levels = starts(args.source)
        fit(
            run,
            History(run.out),
            levels,
            args.source,
            run.out,
            device=args.device,
            seed=args.seed,
            passes=args.passes,
            rehearsal=args.rehearsal,
            label="Teacher",
        )
    finally:
        run.close()


if __name__ == "__main__":
    main()
