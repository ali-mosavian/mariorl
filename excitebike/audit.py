"""Cross-check the self-play frame, win, exploration and simulation counters against the saved inputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from mario_rl.runtime import Run
from mario_rl.runtime import write_json

from .branches import Outcome
from .collect import totals
from .game import COURSES
from .game import PERIOD
from .game import finish_reward
from .search import SIMULATIONS
from .value_search import DEPTH
from .value_search import value_reversals


def by_course(rows: list[dict], dest: Path) -> None:
    with dest.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["course", "race", "completed", "firsts", "clean_firsts", "crashes", "slowdowns", "reward"])
        for m, t in COURSES:
            for race in ("challenge", "final"):
                trials = [r for r in rows if (r["mode"], r["track"], r["race"]) == (m, t, race) and not r["cutoff"]]
                fields = ("first", "clean_first", "crashes", "slowdowns", "reward")
                writer.writerow([f"{m}{t}", race, len(trials), *(sum(r[key] for r in trials) for key in fields)])


def inspect(folder: Path, row: dict) -> int:
    name = row["file"]
    with np.load(folder / "demos" / name) as demo, np.load(folder / "branches" / name) as b:
        trace = demo["trace"]
        outcomes = b["outcomes"]
        ranks = b["ranks"]
        chosen = demo["recommended"]
        moves = demo["actions"]
        n = len(moves)
        if not (n - 1) * PERIOD < int(demo["frames"]) == row["frames"] <= n * PERIOD:
            raise ValueError(f"Incorrect frame count in {name}")
        reward = finish_reward(row["rank"], bool(demo["clean"]))
        if (row["rank"] or 0) != int(demo["rank"]) or reward != row["reward"] or reward != float(demo["reward"]):
            raise ValueError(f"Inconsistent rank or reward in {name}")
        if row["first"] != (row["rank"] == 1) or row["clean_first"] != (reward > 1):
            raise ValueError(f"Unverified first in {name}")
        if trace.shape != (n, SIMULATIONS) or trace.size != row["rollouts"] or outcomes.shape != trace.shape:
            raise ValueError(f"Missing simulations in {name}")
        depth = row.get("depth", DEPTH)
        if trace["inputs"].shape != (n, SIMULATIONS, depth, 2):
            raise ValueError(f"Incorrect search depth in {name}")
        if not np.all(demo["visits"].sum(1) == SIMULATIONS):
            raise ValueError(f"Missing visits in {name}")
        if not np.array_equal(demo["explored"], chosen != moves[:, 1]):
            raise ValueError(f"Exploration label mismatch in {name}")
        if not np.array_equal(ranks == 1, outcomes == Outcome.FIRST) or not np.array_equal(
            ranks > 1, outcomes == Outcome.LOWER
        ):
            raise ValueError(f"Incorrect simulated rank in {name}")
        if (trace["value"][outcomes != Outcome.CUTOFF] != 0).any():
            raise ValueError(f"Terminal leaf received a value estimate in {name}")
        if int(np.count_nonzero(trace["inputs"][..., 0])) != row["decisions"]:
            raise ValueError(f"Incorrect branch count in {name}")
        return int(value_reversals(trace, outcomes, chosen).sum())


def audit(folder: Path, *, run: Run | None = None) -> dict:
    rows = json.loads((folder / "races.json").read_text())
    if len({r["file"] for r in rows}) != len(rows):
        raise ValueError("Duplicate self-play races")
    changes = (
        run.map(inspect, ((folder, row) for row in rows))
        if run is not None and run.workers > 1
        else (inspect(folder, row) for row in rows)
    )
    for row, count in zip(rows, changes, strict=True):
        row["value_changes"] = count
    return reconcile(folder, rows)


def reconcile(folder: Path, rows: list[dict]) -> dict:
    config = json.loads((folder / "collection.json").read_text())
    stats = totals(rows)
    if stats["frames"] != config["budget"]:
        raise ValueError("Unaccounted live frames")
    if len(rows) != len(list((folder / "demos").glob("*.npz"))) or len(rows) != len(
        list((folder / "branches").glob("*.npz"))
    ):
        raise ValueError("Unaccounted training files")
    by_course(rows, folder / "by-track.csv")
    write_json(folder / "verified.json", stats)
    return stats


def check_targets(data: dict, counts: dict) -> None:
    for key, field in (
        ("simulations", "rollouts"),
        ("decisions", "decisions"),
        ("outcomes", "outcomes"),
        ("firsts", "first"),
    ):
        if data[key] != counts[field]:
            raise RuntimeError(f"Training {key} mismatch")
