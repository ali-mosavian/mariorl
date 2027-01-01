"""Run one stage of the multi-room search curriculum and verify all wins."""

from __future__ import annotations

import argparse
from concurrent.futures import Future
from concurrent.futures import as_completed
from itertools import cycle
from itertools import islice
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


def completed_route(path: Path) -> str:
    course, seed, goal = path.stem.rsplit(".", 2)
    # A stopped attempt also writes its closest point. Advancing to the next
    # objective proves that the previous goal really was reached.
    reached = sorted(
        r["seed"] for r in read(path.parent / "episodes.json") if r["course"] == course and r["stage"] > int(goal)
    )
    if not reached:
        raise ValueError(f"No completed predecessor for {path}")
    preferred = int(seed)
    actual = preferred if preferred in reached else reached[preferred % len(reached)]
    return str(path.with_name(f"{course}.{actual}.{goal}.route"))


def prepare(row: dict, config: dict) -> dict:
    job = dict(row, climb=config["climb"], boss=config["boss"])
    if job.get("path") and (seek := job.get("stop")):
        path = Path(job["path"])
        if not path.exists() or path.stat().st_size < seek:
            job["approach"] = config["approaches"][job["course"]]
            del job["path"]
    if config.get("require_progress"):
        job["path"] = completed_route(Path(job["path"]))
    return job


def tasks(config: dict) -> list:
    if "spec" in config:
        return [prepare(row, config) for row in read(PLANS / config["spec"])]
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


type SearchJob = tuple[dict, str | dict]


def missing_courses() -> list[str]:
    return read(Path("verified/remaining.json"))


def require_coverage() -> None:
    if missing := missing_courses():
        raise ValueError(f"Unverified courses: {', '.join(missing)}")


def reserve(plans: dict, missing: list[str], attempts: int, seed: int) -> list[SearchJob]:
    jobs = []
    for name in sorted(missing):
        options = [
            (p, course) for p in plans.values() for course in p.get("courses", []) if course.partition(":")[0] == name
        ]
        if not options:
            raise ValueError(f"No search planned for {name}")
        phase = max(Curriculum[p["phase"]] for p, _ in options)
        best = [(p, course) for p, course in options if Curriculum[p["phase"]] == phase]
        jobs.extend((dict(p, seed=seed), course) for p, course in islice(cycle(best), attempts))
    return jobs


def schedule(plan: dict, name: str) -> list[SearchJob]:
    if name in plan["search"]:
        config = plan["search"][name]
        return [(config, t) for t in tasks(config)]
    config = plan["retries"][name]
    missing = missing_courses()
    if "objectives" not in config:
        return reserve(plan["search"], missing, config["attempts"], config["seed"])
    jobs = []
    for name in sorted(missing):
        if name not in config["objectives"]:
            continue
        spec = dict(config["objectives"][name])
        if config["require_progress"]:
            spec["path"] = completed_route(Path(spec["path"]))
        jobs.extend([(config, spec)] * config["attempts"])
    return jobs


def collect(name: str, out: Path, workers: int) -> None:
    specs = schedule(read(PLANS / "search.json"), name)
    if not specs:
        return
    (out / "traces").mkdir(parents=True)
    run = Run(out, workers, rom_path, monitor=True)
    try:
        levels = {s.course.name: s for s in starts()}
        with run.stage("Archive search"):
            jobs = [submit(run, levels, config, i, task) for i, (config, task) in enumerate(specs)]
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
    if args.name == "verify":
        require_coverage()
    else:
        collect(args.name, args.out or Path(args.name), args.workers)


if __name__ == "__main__":
    main()
