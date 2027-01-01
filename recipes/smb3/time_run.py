"""Continue from an accepted policy with MCTS and a time bonus on every verified clear."""

from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

import torch
from batches import update
from distributed import Hub
from jobs import run
from progress import budget
from progress import check_frames
from progress import review_due
from recipe_io import PLANS
from recipe_io import digest
from recipe_io import read
from sweeps import Sweeps
from time_routes import baseline_rows

from mario_rl.outcomes import Result
from mario_rl.runtime import write_json
from mario_rl.transport import connection
from mario_rl.transport import connection_args
from smb3.atlas import starts
from smb3.rewards import TimeBonus


def measured(folder: Path, rate: float) -> dict:
    rows = [r for r in read(folder / "episodes.json") if not r["interrupted"]]
    won = [r for r in rows if r["result"] == "WIN"]
    standard = [r for r in rows if r["delay"] == 0 and r["mistake"] is None]
    for r in rows:
        result = Result[r["result"]]
        expected = TimeBonus(r["start_time"], rate, r["time_left"]).report(result)
        if any(r[k] != v for k, v in expected.items()):
            raise ValueError(f"Inconsistent time bonus for {r['course']}")
    return dict(
        trials=len(rows),
        wins=len(won),
        standard_trials=len(standard),
        standard_wins=sum(r["result"] == "WIN" for r in standard),
        ticks=sum(r["time_left"] for r in won),
        bonus=sum(r["time_bonus"] for r in won),
        reward=sum(r["reward"] for r in rows),
    )


def refresh(folder: Path, actor: Path, seed: int, workers: int) -> None:
    for retry in range(13):
        try:
            update(folder, actor, seed, workers)
            return
        except torch.OutOfMemoryError:
            if retry == 12:
                raise
            print(f"GPU busy, retaining {folder} for another value update", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(5)


def train(hub: Hub, actor: Path, workers: int, *, through: int | None = None) -> None:
    schedule = hub.schedule
    history = []
    start = None
    sweep = Sweeps(hub.names, schedule, baseline_rows(Path("../zero"))) if "sweep" in schedule else None
    goal = budget(schedule) if sweep else hub.last * schedule["frames"]
    total = 0
    if through is not None:
        if not sweep or through < 1:
            raise ValueError("A positive stopping sweep requires a sweep schedule")
        if Path("progress.json").exists() and len(read(Path("progress.json"))) > through:
            raise ValueError("Requested sweep has already been passed")
    while total < goal and (through is None or len(history) < through):
        turn = len(history) + 1
        folder = Path(f"v{turn:02}")
        allocation = sweep.assign(turn) if sweep else None
        if (folder / "results.json").exists():
            stats = read(folder / "results.json")
            if read(folder / "plan.json")["sha256"] != digest(actor):
                raise ValueError("Stored batch has a different actor")
        else:
            hub.begin(turn, folder, actor, allocation)
            stats = hub.complete()
        if sweep:
            sweep.check(read(folder / "episodes.json"), turn)
        metrics = measured(folder, schedule["time_bonus"])
        write_json(folder / "rewards.json", metrics)
        print(
            f"Standard {metrics['standard_wins']}/{metrics['standard_trials']} | time bonus {metrics['bonus']:.3f}",
            flush=True,
        )
        if start is None:
            start = (folder / "plan.json").stat().st_mtime
        if stats["turn"] != turn:
            raise ValueError("Mismatched turn")
        check_frames(schedule, stats["frames"])
        previous = total
        total += stats["frames"]
        review = review_due(schedule, previous, total)
        if sweep and (total >= goal or turn == through):
            hub.finished.set()
        seed = schedule["value_seed"] + turn - 1
        updated = folder / "update.json"
        if not updated.exists():
            refresh(folder, actor, seed, workers)
        record = read(updated)
        candidate = folder / "updated.pt"
        if (
            record["actor"] != digest(actor)
            or record["updated"] != digest(candidate)
            or record["seed"] != seed
            or sum(record["counts"]) != stats["visits"]
        ):
            raise ValueError("Stored checkpoint does not match the collected batch")
        actor = candidate
        endpoint = updated
        if review:
            torch.cuda.empty_cache()
            target = Path(f"policy-{turn:02}")
            endpoint = target / "selection.json"
            if not endpoint.exists():
                run("improve_time.py", "--actor", actor, "--turn", turn, "--out", target, "--workers", workers)
            decision = read(endpoint)
            if decision["prior"] != digest(actor) or digest(target / "policy.pt") != decision["sha256"]:
                raise ValueError("The previous policy decision does not belong to this checkpoint")
            actor = target / "policy.pt"
            if sweep:
                sweep.set_policy(baseline_rows(Path(decision["evaluation"])))
        elapsed = endpoint.stat().st_mtime - start
        if elapsed <= 0:
            raise ValueError("Invalid training timestamps")
        item = dict(
            turn=turn,
            frames=total,
            review=review,
            elapsed=elapsed,
            collection_fps=stats["fps"],
            fps=total / elapsed,
            metrics=metrics,
            actor=str(actor),
            sha256=digest(actor),
        )
        history.append(item)
        write_json(Path("progress.json"), history)
        print(f"Completed {total:,} physical frames in {elapsed:.1f}s @ {total / elapsed:,.0f} fps", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    connection_args(parser)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--through-sweep", type=int, help="Stop after this complete sweep without changing the schedule")
    mode.add_argument("--fixed-frames", action="store_true", help="Reproduce the original per-worker frame quotas")
    args = parser.parse_args()
    actor = args.actor.resolve()
    endpoint = connection(args.bind, args.port, args.key_file)
    args.out.mkdir(parents=True, exist_ok=True)
    os.chdir(args.out)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    schedule = read(PLANS / "time.json")
    if not args.fixed_frames:
        schedule.update(read(PLANS / "sweeps.json"))
    schedule["rates"] = [schedule["rates"]] * schedule["rounds"]
    manifest = Path("run.json")
    config = dict(actor=digest(actor), schedule=schedule, workers=args.workers)
    if manifest.exists() and read(manifest) != config:
        raise ValueError("Cannot resume a run under a different plan or checkpoint")
    if not manifest.exists():
        write_json(manifest, config)
    levels = starts()
    with Hub(*endpoint, schedule, levels, schedule["rounds"]).online() as hub:
        train(hub, actor, args.workers, through=args.through_sweep)


if __name__ == "__main__":
    main()
