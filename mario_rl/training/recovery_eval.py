"""Evaluate and cache immutable policies on matched independent starts."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from dataclasses import asdict
from functools import lru_cache
from itertools import batched
from pathlib import Path
from statistics import fmean

import torch

from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import play_trials
from mario_rl.models.level_policy import load_policy
from mario_rl.models.moving import MovingResponse
from mario_rl.models.moving import load_response
from mario_rl.models.reaction import Responses
from mario_rl.models.reaction import responses
from mario_rl.training.interventions import Trial


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict | list:
    return json.loads(path.read_text())


def save(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@lru_cache(maxsize=1)
def checkpoint(path: Path, sha: str) -> torch.nn.Module:
    if digest(path) != sha:
        raise ValueError(f"Checkpoint changed during play: {path}")
    return load_policy(str(path), "cpu")


@lru_cache(maxsize=1)
def moving_controller(path: Path, sha: str, teacher: str) -> MovingResponse:
    if digest(path) != sha:
        raise ValueError(f"Moving controller changed during play: {path}")
    return load_response(path, teacher)


def test_batch(
    path: Path,
    sha: str,
    jobs: tuple[Trial, ...],
    render: bool,
    cap: int,
    choices: Responses | None = None,
    movement: tuple[Path, str] | None = None,
) -> dict:
    model = checkpoint(path, sha)
    controller = moving_controller(*movement, sha) if movement is not None else None
    started = time.process_time()
    rows = play_trials(model, list(jobs), render=render, cap=cap, responses=choices, movement=controller)
    return {"rows": rows, "cpu": time.process_time() - started}


def by_level(rows: list[dict]) -> list[dict]:
    result = []
    groups = sorted({tuple(r["level"]) for r in rows})
    for level in [*groups, None]:
        subset = [r for r in rows if level is None or tuple(r["level"]) == level]
        changed = [r for r in subset if r["changed"]]
        scores = [r["discounted_return"] for r in subset if r["discounted_return"] is not None]
        result.append(
            {
                "level": "%d-%d" % level if level else "total",
                "attempts": len(subset),
                "clears": sum(r["clear"] for r in subset),
                "changed": len(changed),
                "recovered": sum(r["clear"] for r in changed),
                "before_control": sum(r["outcome"] == End.EARLY for r in subset),
                "ended_early": sum(r["requested"] >= 0 and r["intended"] < 0 for r in subset),
                "scored": len(scores),
                "mean_return": fmean(scores) if scores else None,
                "winning_sequences": len({r["controls_sha256"] for r in subset if r["clear"]}),
            }
        )
    return result


def evaluate(
    path: Path,
    jobs: list[Trial],
    stem: Path,
    workers: int,
    *,
    render: bool = True,
    cap: int = 2600,
    memory: Path | None = None,
    movement: Path | None = None,
) -> list[dict]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    file = stem.with_suffix(".json")
    sha = digest(path)
    config = {
        "checkpoint": sha,
        "schedule": hashlib.sha256(json.dumps([asdict(t) for t in jobs]).encode()).hexdigest(),
        "render": render,
        "cap": cap,
    }
    choices = None
    if memory is not None:
        specification = read(memory)
        if specification["teacher"] != sha:
            raise ValueError("Recovery options belong to a different teacher")
        choices = responses(specification)
        config["memory"] = digest(memory)
    mover = None
    if movement is not None:
        config["movement"] = digest(movement)
        mover = (movement, config["movement"])
    started = time.monotonic()
    if not jobs or len(set(jobs)) != len(jobs):
        raise ValueError("An evaluation needs unique trials")
    if file.exists():
        held = read(file)
        if held["config"] != config or len(held["rows"]) != len(jobs):
            raise ValueError(f"Different or incomplete evaluation at {file}")
        rows = held["rows"]
        cpu = held["cpu"]
    else:
        grouped = defaultdict(list)
        for t in jobs:
            grouped[t.level].append(t)
        rows = []
        cpu = 0.0
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            tasks = [
                pool.submit(test_batch, path, sha, batch, render, cap, choices, mover)
                for group in grouped.values()
                for batch in batched(group, 16)
            ]
            for future in as_completed(tasks):
                block = future.result()
                cpu += block["cpu"]
                rows.extend(block["rows"])
                if len(rows) % 128 == 0 and len(rows) < len(jobs):
                    print(stem.name, len(rows), "/", len(jobs), flush=True)
        rows.sort(key=lambda r: (r["level"], r["delay"], r["requested"]))
        save(file, {"config": config, "cpu": cpu, "seconds": time.monotonic() - started, "rows": rows})
    report = by_level(rows)
    write_csv(stem.with_suffix(".csv"), report)
    total = report[-1]
    print(
        stem.name,
        "clears",
        total["clears"],
        "/",
        total["attempts"],
        "recovered",
        total["recovered"],
        "/",
        total["changed"],
        "cpu",
        round(cpu, 2),
        flush=True,
    )
    return rows
