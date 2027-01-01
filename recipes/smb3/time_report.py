"""Audit complete MCTS batches, including any interrupted learner, and plot the selected policies."""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

from progress import budget
from progress import check_frames
from progress import review_due
from recipe_io import digest
from recipe_io import read
from sweeps import Sweeps
from time_plot import plot
from time_routes import baseline_rows
from time_run import measured

from mario_rl.runtime import write_json


def csv_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def decision(base: Path, frames: int, accepted: bool) -> dict:
    scores = read(base / "summary.json")
    return dict(
        millions=frames / 1e6,
        accepted=accepted,
        wins=scores["wins"],
        trials=scores["trials"],
        ticks=scores["time_left"],
        frames=scores["frames"],
        reward=scores["total_reward"] / scores["trials"],
    )


def segments(batches: list[dict]) -> list[dict]:
    # Only worker re-registration starts a new session. Keep learner updates and retries in the same interval.
    result = []
    for number, batch in enumerate(batches, 1):
        if not result or batch["startup"]:
            result.append(dict(first=number, started=batch["started"], frames=0))
        part = result[-1]
        seconds = batch["ended"] - part["started"]
        if seconds <= 0:
            raise ValueError("Nonpositive worker session duration")
        part["frames"] += batch["frames"]
        part.update(last=number, ended=batch["ended"], seconds=seconds, fps=part["frames"] / seconds)
    return result


def audit(run: Path, zero: Path, out: Path) -> tuple[list[dict], list[dict]]:
    config = read(run / "run.json")
    schedule = config["schedule"]
    initial = baseline_rows(zero)
    selected = initial
    fingerprint = config["actor"]
    if read(zero / "summary.json")["sha256"] != fingerprint:
        raise ValueError("Wrong baseline for this run")
    policies = [decision(zero, 0, True)]
    batches = []
    allocation = []
    per_course = {name: Counter() for name in initial}
    start = (run / "v01" / "plan.json").stat().st_mtime
    collection = 0.0
    total = 0
    hosts = Counter()
    sweep = Sweeps(list(initial), schedule, initial) if "sweep" in schedule else None
    while total < budget(schedule):
        turn = len(batches) + 1
        folder = run / f"v{turn:02}"
        updated = folder / "update.json"
        if not updated.exists():
            break
        raw = read(folder / "results.json")
        check_frames(schedule, raw["frames"])
        review = review_due(schedule, total, total + raw["frames"])
        gate = run / f"policy-{turn:02}"
        if review and not (gate / "selection.json").exists():
            break
        plan = read(folder / "plan.json")
        record = read(updated)
        if not (
            raw["turn"] == turn == plan["turn"]
            and record["actor"] == fingerprint == plan["actor_sha256"]
            and set(raw["hosts"]) == set(schedule["roles"])
            and {s["actor"] for s in raw["hosts"].values()} == {fingerprint}
        ):
            raise ValueError(f"Different budget or actor for {folder}")
        if (
            raw["frames"] != raw["startup"] + sum(s["frames"] for s in raw["hosts"].values())
            or sum(record["counts"]) != raw["visits"]
            or record["updated"] != digest(folder / "updated.pt")
        ):
            raise ValueError(f"Batch totals do not match for {folder}")
        fingerprint = record["updated"]
        hosts.update({name: s["frames"] for name, s in raw["hosts"].items()})
        total += raw["frames"]
        collection += raw["seconds"]
        endpoint = updated
        entries = read(folder / "episodes.json")
        if sweep:
            allocation.extend(sweep.allocation(turn))
            sweep.check(entries, turn)
        played = [r for r in entries if not r["interrupted"]]
        for r in played:
            counts = per_course[r["course"]]
            counts["trials"] += 1
            if sweep:
                counts["extra_trials" if r["extra"] else "base_trials"] += 1
                counts["extra_wins" if r["extra"] else "base_wins"] += r["result"] == "WIN"
                counts["emulator_frames"] += r["used"]
            counts["wins"] += r["result"] == "WIN"
            if r["delay"] == 0 and r["mistake"] is None:
                counts["standard_trials"] += 1
                counts["standard_wins"] += r["result"] == "WIN"
            if r["changed"]:
                counts["mistakes"] += 1
                counts["recovered"] += r["result"] == "WIN"
        metrics = measured(folder, schedule["time_bonus"])
        standard = sum(r["reward"] for r in played if r["delay"] == 0 and r["mistake"] is None)
        if review:
            endpoint = gate / "selection.json"
            pick = read(endpoint)
            if pick["prior"] != fingerprint or pick["sha256"] != digest(gate / "policy.pt"):
                raise ValueError("Invalid promotion chain")
            fingerprint = pick["sha256"]
            source = run / pick["evaluation"]
            selected = baseline_rows(source)
            if selected.keys() != initial.keys():
                raise ValueError("Course catalog changed")
            if sweep:
                sweep.set_policy(selected)
            policies.append(decision(source, total, pick["accepted"]))
        elapsed = endpoint.stat().st_mtime - start
        batches.append(
            dict(
                millions=total / 1e6,
                seconds=elapsed,
                startup=raw["startup"],
                started=(folder / "plan.json").stat().st_mtime,
                ended=endpoint.stat().st_mtime,
                collection_seconds=collection,
                throughput=total / elapsed,
                search_fps=raw["fps"],
                frames=raw["frames"],
                live=raw["live"],
                visits=raw["visits"],
                truncated=len(entries) - len(played),
                mean_reward=metrics["reward"] / metrics["trials"],
                standard_reward=standard / metrics["standard_trials"] if metrics["standard_trials"] else None,
                **metrics,
                value_loss=record["loss"],
                value_updates=record["updates"],
                sha256=fingerprint,
            )
        )
    if not batches:
        raise ValueError("No complete batch")
    courses = []
    for name, row in selected.items():
        count = per_course[name]
        ref = initial[name]
        courses.append(
            dict(
                course=name,
                before=ref["time_left"],
                after=row["time_left"],
                ticks_saved=row["time_left"] - ref["time_left"],
                frames_saved=ref["frames"] - row["frames"],
                **(
                    {k: count[k] for k in ("base_trials", "base_wins", "extra_trials", "extra_wins", "emulator_frames")}
                    if sweep
                    else {}
                ),
                **{
                    k: count[k] for k in ("wins", "trials", "standard_wins", "standard_trials", "recovered", "mistakes")
                },
            )
        )
    csv_rows(out / "courses.csv", courses)
    csv_rows(out / "batches.csv", batches)
    csv_rows(out / "policies.csv", policies)
    sessions = segments(batches)
    csv_rows(out / "sessions.csv", sessions)
    active = sum(session["seconds"] for session in sessions)
    latest = batches[-1]
    totals = {
        key: sum(b[key] for b in batches)
        for key in (
            "frames",
            "visits",
            "truncated",
            "wins",
            "trials",
            "standard_wins",
            "standard_trials",
            "live",
            "value_updates",
        )
    }
    coverage = {}
    if sweep:
        csv_rows(out / "allocation.csv", allocation)
        coverage = dict(
            sweeps=len(batches),
            extra_trials=sum(row["extra_trials"] for row in courses),
            min_trials=min(row["trials"] for row in courses),
            max_trials=max(row["trials"] for row in courses),
        )
    summary = dict(
        **totals,
        **coverage,
        host_frames=dict(hosts),
        collection_seconds=latest["collection_seconds"],
        elapsed=latest["seconds"],
        active_seconds=active,
        active_fps=total / active,
        fps=latest["throughput"],
        checkpoint=latest["sha256"],
        faster=sum(row["ticks_saved"] > 0 for row in courses),
        slower=sum(row["ticks_saved"] < 0 for row in courses),
        policy=policies[-1],
    )
    write_json(out / "summary.json", summary)
    print(summary)
    return batches, policies


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--zero", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="Refresh the report until all scheduled updates complete")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    schedule = read(args.run / "run.json")["schedule"]
    last = 0
    while True:
        path = args.run / "progress.json"
        ready = len(read(path)) if path.exists() else 0
        if ready > last:
            batches, policies = audit(args.run, args.zero, args.out)
            plot(args.out / "rewards.png", batches, policies)
            last = len(batches)
        if not args.watch or (last and sum(b["frames"] for b in batches) >= budget(schedule)):
            break
        time.sleep(2)


if __name__ == "__main__":
    main()
