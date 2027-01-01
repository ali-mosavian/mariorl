"""Copy completed sweeps to a fresh run and replay their wins under the current finish clock."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from recipe_io import digest
from recipe_io import read
from rescore import rescore
from time_eval import evaluate

from mario_rl.runtime import write_json


def copy_completed(source: Path, root: Path, through: int | None) -> list[dict]:
    records = read(source / "progress.json")
    count = len(records) if through is None else through
    if not 0 < count <= len(records):
        raise ValueError("Requested prefix of completed sweeps is unavailable")
    history = records[:count]
    root.mkdir(parents=True)
    shutil.copy2(source / "run.json", root / "run.json")
    for number, record in enumerate(history, 1):
        if record["turn"] != number:
            raise ValueError("Incomplete history")
        folder = f"v{number:02}"
        shutil.copytree(source / folder, root / folder)
        if record["review"]:
            policy = f"policy-{number:02}"
            shutil.copytree(source / policy, root / policy)
        if digest(root / record["actor"]) != record["sha256"]:
            raise ValueError(f"Checkpoint changed at sweep {number}")
    write_json(root / "progress.json", history)
    return history


def remeasure(model: Path, previous: Path, destination: Path, workers: int, schedule: dict) -> None:
    if digest(model) != read(previous / "summary.json")["sha256"]:
        raise ValueError("Baseline belongs to a different checkpoint")
    rows = evaluate(model, destination, workers, schedule)
    for row in rows:
        path = f"{row['course']}.samples"
        if row["result"] != "WIN" or digest(previous / path) != digest(destination / path):
            raise ValueError(f"Policy inputs changed on {row['course']}")


def prepare(source: Path, actor: Path, out: Path, through: int | None, workers: int) -> None:
    config = read(source / "run.json")
    if "sweep" not in config["schedule"] or digest(actor) != config["actor"]:
        raise ValueError("Expected the starting policy and its sweep schedule")
    root = out / "training"
    history = copy_completed(source, root, through)
    remeasure(actor, source.parent / "zero", out / "zero", workers, config["schedule"])
    for item in history:
        if not item["review"]:
            continue
        policy = root / f"policy-{item['turn']:02}"
        decision = read(policy / "selection.json")
        if decision["accepted"]:
            current = root / decision["evaluation"]
            previous = policy / "recorded"
            current.rename(previous)
            remeasure(policy / "policy.pt", previous, current, workers, config["schedule"])
    rescore(root, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", type=int)
    parser.add_argument("--workers", type=int, required=True)
    prepare(**vars(parser.parse_args()))
