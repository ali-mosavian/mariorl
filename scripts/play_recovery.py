"""Play a level from reset with online recovery, or repeat it on a schedule of single-input mistakes."""

from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import start
from mario_rl.mcts.rollout import End
from mario_rl.training.guided_audit import SEARCH_CAP
from mario_rl.training.interventions import Trial, seed_for, read_schedule
from mario_rl.training.live_recovery import play_live
from mario_rl.training.recovery_eval import by_level, digest, read, save, write_csv
from scripts.evaluate_response_search import equipment


def one(teacher: Path, actor: Path, memory: Path, dest: Path, cfg: dict, trial: Trial) -> dict:
    name = "%d-%d-%04d" % (*trial.level, trial.delay)
    path = dest / (name + ".json")
    if path.exists():
        saved = read(path)
        if saved["config"] != cfg or Trial(**(saved["trial"] | {"level": tuple(saved["trial"]["level"])})) != trial:
            raise ValueError(f"Different live game in {path}")
        return saved["row"]
    parent, policy, learned = equipment(teacher, cfg["teacher"], actor, cfg["actor"], memory, cfg["memory"])
    then = time.process_time()
    live = start(trial.level)
    index = -1
    intended = -1
    forced = -1

    def deliver(command: int) -> int:
        nonlocal index, intended, forced
        index += 1
        if index != trial.at:
            return command
        intended = command
        forced = trial.execute(command)
        return forced

    if idle(live, trial.delay, True):
        row = play_live(parent, learned, policy, live, trial.level, deliver, seed_for(cfg["seed"], name), cfg["cap"])
    else:
        row = {
            "level": trial.level,
            "clear": False,
            "changed": False,
            "detected_at": -1,
            "outcome": End.EARLY,
            "discounted_return": None,
            "controls_sha256": hashlib.sha256(b"").hexdigest(),
            "ram": hashlib.sha256(live.ram_buffer()).hexdigest(),
            "x": position(live),
            "peak": position(live),
            "proposal": None,
            "actions": "",
            "frames": 0,
            "ending_frames": 0,
            "simulations": 0,
            "probes": 0,
            "forecast": 0,
            "state": None,
            "planning_cpu": 0.0,
            "snapshot_cpu": 0.0,
        }
    row.update(
        delay=trial.delay,
        requested=trial.at,
        intended=intended,
        forced=forced,
        rendered=True,
        cpu=time.process_time() - then,
    )
    if row["changed"] != (forced != intended) or row["detected_at"] != (trial.at if row["changed"] else -1):
        raise RuntimeError("Observed a different fault from the input delivered")
    save(path, {"config": cfg, "trial": asdict(trial), "row": row})
    return row


def run(
    teacher: Path, actor: Path, memory: Path, dest: Path, items: list[Trial], workers: int, cap: int, seed: int
) -> dict:
    if not items or workers < 1 or cap < 1 or len({(t.level, t.delay) for t in items}) != len(items):
        raise ValueError("Expected distinct level starts and a positive cap and worker count")
    cfg = {"teacher": digest(teacher), "actor": digest(actor), "memory": digest(memory), "cap": cap, "seed": seed}
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / "run.json"
    manifest = {"config": cfg, "trials": [asdict(t) | {"level": list(t.level)} for t in items]}
    if file.exists() and read(file) != manifest:
        raise ValueError("Use a new folder for different games")
    save(file, manifest)
    rows = []
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        tasks = [pool.submit(one, teacher, actor, memory, dest, cfg, t) for t in items]
        for task in as_completed(tasks):
            rows.append(task.result())
            if len(rows) % 16 == 0:
                write_csv(dest / "levels.csv", by_level(rows))
                print("Live games", len(rows), "/", len(items), "clears", sum(r["clear"] for r in rows), flush=True)
    rows.sort(key=lambda r: (tuple(r["level"]), r["delay"]))
    stats = by_level(rows)
    write_csv(dest / "levels.csv", stats)
    report = stats[-1] | {
        k: sum(r[k] for r in rows) for k in ("simulations", "probes", "planning_cpu", "snapshot_cpu", "cpu")
    }
    save(dest / "results.json", {"config": cfg, "summary": report, "rows": rows})
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "actor", "memory", "output"):
        p.add_argument(name, type=Path)
    start_mode = p.add_mutually_exclusive_group(required=True)
    start_mode.add_argument("--schedule", type=Path)
    start_mode.add_argument("--level", type=str)
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--change", nargs=2, type=int, metavar=("DECISION", "BUTTON"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cap", type=int, default=SEARCH_CAP)
    p.add_argument("--seed", type=int, default=291217)
    a = p.parse_args()
    if a.schedule:
        if a.delay or a.change:
            p.error("Supply the intervention in the schedule or use --level")
        cases = read_schedule(a.schedule)
    else:
        level = tuple(map(int, a.level.split("-")))
        cases = [Trial(level, a.delay, *(a.change or (-1, -1)))]
    print(run(a.teacher, a.actor, a.memory, a.output, cases, a.workers, a.cap, a.seed))


if __name__ == "__main__":
    main()
