"""Collect verified MCTS demonstrations and train one greedy Excitebike policy."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import as_completed
from pathlib import Path

import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .branches import build
from .demonstrate import collect
from .demonstrate import extend
from .evaluate import play
from .evaluate import report
from .evaluate import summary
from .evaluate import test_cases
from .game import COURSES
from .game import rom_path
from .learn import fit
from .plots import plot
from .selfplay import investigate
from .targets import Samples
from .targets import samples

DELAYS = (0, 4, 11, 19, 32, 48, 2, 6, 8, 10, 14, 16, 18, 20, 22, 26, 28, 30, 34, 36, 38, 40)
PRACTICE = (42, 44, 46, 50, 52, 54)
VALIDATION = (0, 1, 24, 9, 47)
PASSES = 4
EPOCHS = (20, 40, 80, 120, 160)


def pair(folder: Path, mode: str, track: int, delay: int) -> tuple[list[dict], list[dict], list[dict]]:
    races = collect(folder / "demos", mode, track, delay, perturb=delay in PRACTICE)
    counts = build(folder, mode, track, delay)
    series = extend(folder, mode) if (delay, track) == (0, 1) else []
    return races, counts, series


def teacher(run: Run) -> list[Path]:
    args = [(run.out, mode, track, delay) for delay in DELAYS + PRACTICE for mode, track in COURSES]
    with run.stage("MCTS, rendered replay and branch labels"):
        jobs = [run.submit(pair, *params) for params in args]
        for done, job in enumerate(as_completed(jobs), 1):
            job.result()
            if done % 10 == 0 or done == len(jobs):
                run.log()
                print(f"{done}/{len(jobs)} starts verified, {int(run.meter[0]):,} frames", flush=True)
        data = [job.result() for job in jobs]
        for tag, group in zip(("races", "counts", "series"), zip(*data, strict=True), strict=True):
            write_json(run.out / f"{tag}.json", [row for seq in group for row in seq])
    return list((run.out / "demos").glob("*.npz"))


def train(run: Run, data: Samples, out: Path, passes: int, contact: bool) -> None:
    history = []
    name = "all branches" if passes else "imitation only"
    checkpoints = fit(data, out, EPOCHS, passes, contact=contact)
    for step in range(len(EPOCHS) + 1):
        with run.stage(f"{name} training {step + 1}"):
            path, stats = next(checkpoints)
        with run.stage(f"{name} validation {step + 1}"):
            rows = [row for seq in run.map(play, test_cases(path, VALIDATION, False)) for row in seq]
            scores = summary(rows)
            standard = summary([r for r in rows if r["delay"] == 0])
            history.append(dict(**stats, **scores, standard=standard["pairs"]))
            print(history[-1], flush=True)
            write_json(out / f"{path.stem}.json", rows)
            write_json(out / "rewards.json", history)
            plot(history, out / "rewards.png")
    if history[-1]["branch_inputs"] != data.counts["decisions"] * passes:
        raise RuntimeError("Incomplete simulation coverage")


def selfplay(run: Run, policy: Path, paths: list[Path]) -> list[Path]:
    starts = {p.name: p for p in paths if p.stem.endswith("-challenge")}
    folder = run.out / "selfplay"
    write_json(folder / "actor.json", dict(sha256=hashlib.sha256(policy.read_bytes()).hexdigest()))
    for part in ("demos", "branches"):
        (folder / part).mkdir(parents=True)
    jobs = [
        (policy, folder, starts[f"{m}{t}-{d}-challenge.npz"], m, t, d, final)
        for d in DELAYS + PRACTICE
        for m, t in COURSES
        if m == "B" or t >= 4
        for final in (False, True)
    ]
    with run.stage("Student mistakes and MCTS alternatives"):
        results = run.map(investigate, jobs)
        write_json(folder / "races.json", results)
    return [folder / "demos" / row["file"] for row in results]


def run_experiment(run: Run, sources: list[Path], compare: bool, actor: Path | None, contact: bool) -> None:
    if sources:
        paths = []
        for src in sources:
            files = list((src / "demos").glob("*.npz"))
            if not files:
                raise ValueError(f"No demonstrations in {src}")
            paths.extend(files)
    else:
        paths = teacher(run)
    if actor is not None:
        paths.extend(selfplay(run, actor, paths))
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Duplicate training races")
    with run.stage("Prepare targets"):
        data = samples(paths, "cuda" if torch.cuda.is_available() else "cpu", recovery=actor is not None, run=run)
        write_json(run.out / "training.json", dict(**data.counts, files=sorted(p.name for p in paths)))
        print(data.counts, flush=True)
    train(run, data, run.out, PASSES, contact)
    if compare:
        train(run, data, run.out / "control", 0, contact)
    del data
    with run.stage("Hold A"):
        rows = [row for seq in run.map(play, test_cases(None, (0,))) for row in seq]
        write_json(run.out / "baseline.json", rows)
    report(run, run.out / "policy.pt", run.out / "evaluation")
    if compare:
        report(run, run.out / "control" / "policy.pt", run.out / "control" / "evaluation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--source", type=Path, action="append", default=[], help="Reuse a verified collection")
    parser.add_argument("--compare", action="store_true", help="Also train without auxiliary branch losses")
    parser.add_argument("--actor", type=Path, help="Use a frozen student to collect additional recovery examples")
    parser.add_argument(
        "--joint-rivals", action="store_true", help="Train the initial actor with a joint rival encoder"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        run_experiment(run, args.source, args.compare, args.actor, not args.joint_rivals)
    finally:
        run.close()


if __name__ == "__main__":
    main()
