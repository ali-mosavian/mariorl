"""Evaluate feedback after changed inputs with the original policy, an optional waiting response and a moving controller."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mario_rl.training.interventions import read_schedule
from mario_rl.training.recovery_eval import evaluate, read, write_csv
from scripts.evaluate_command_memory import check_feedback


def run(
    parent: Path,
    schedule: Path,
    dest: Path,
    weights: list[Path],
    memory: Path | None,
    reference: Path | None,
    workers: int,
) -> list[dict]:
    torch.set_num_threads(1)
    trials = read_schedule(schedule)
    dest.mkdir(parents=True, exist_ok=True)
    names = [p.stem for p in weights]
    if len(set(names)) != len(names) or "baseline" in names:
        raise ValueError("Expected distinct controller names")
    if reference is not None and (reference.suffix != ".json" or not reference.is_file()):
        raise ValueError("Expected reference results from these trials")
    teacher = reference.with_suffix("") if reference is not None else dest / "baseline"
    rows = evaluate(parent, trials, teacher, workers)
    stats = []
    for path in weights:
        stem = dest / path.stem
        result = evaluate(parent, trials, stem, workers, memory=memory, movement=path)
        data = read(stem.with_suffix(".json"))
        scores = check_feedback(result, rows)
        stats.append({"controller": path.stem, "cpu": data["cpu"], **scores})
        print(
            path.stem,
            "wins gained",
            scores["rescued"],
            "lost",
            scores["lost"],
            "responses",
            scores["responses"],
            flush=True,
        )
    write_csv(dest / "summary.csv", stats)
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pretrained", type=Path)
    p.add_argument("schedule", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--memory", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.pretrained, a.schedule, a.output, a.weights, a.memory, a.reference, a.workers)


if __name__ == "__main__":
    main()
