"""Run one stage of the multi-room search curriculum and verify all wins."""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from concurrent.futures import as_completed
from pathlib import Path

from explore import propose
from frontier import Curriculum
from goals import solve
from recipe_io import PLANS
from recipe_io import read

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.game import rom_path


def anchors(sources: list[str], spec: str) -> list[Path]:
    name, *args = spec.split(":")
    room = args[0] if args else "*"
    return sorted(p for directory in sources for p in Path(directory).glob(f"{name}.*.{room}.route"))


def tasks(config: dict) -> list:
    if "spec" in config:
        return [dict(row, climb=config["climb"], boss=config["boss"]) for row in read(PLANS / config["spec"])]
    return config["courses"]


def submit(run: Run, levels: dict[str, Start], config: dict, index: int, task: str | dict) -> Future:
    path = Path(config["actor"])
    seed = config["seed"] + index
    if isinstance(task, dict):
        return run.submit(solve, levels[task["course"]], path, run.out, index, seed, task, config["sims"])
    phase = Curriculum[config["phase"]]
    history = anchors(config["predecessors"], task)
    return run.submit(
        propose,
        levels[task.split(":")[0]],
        path,
        run.out,
        index,
        seed,
        config["plans"],
        config["sims"],
        task,
        phase,
        history,
    )


def collect(name: str, out: Path, workers: int) -> None:
    config = read(PLANS / "search.json")["search"][name]
    (out / "traces").mkdir(parents=True)
    run = Run(out, workers, rom_path, monitor=True)
    try:
        levels = {s.course.name: s for s in starts()}
        with run.stage("Archive search"):
            jobs = [submit(run, levels, config, i, task) for i, task in enumerate(tasks(config))]
            rows = []
            for future in as_completed(jobs):
                rows.append(future.result())
                write_json(out / "episodes.json", sorted(rows, key=lambda row: row["index"]))
    finally:
        run.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    collect(args.name, args.out or Path(args.name), args.workers)


if __name__ == "__main__":
    main()
