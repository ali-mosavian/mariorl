"""Audit complete MCTS batches, including any interrupted learner, and plot the selected policies."""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from progress import budget
from progress import check_frames
from progress import review_due
from recipe_io import digest
from recipe_io import read
from sweeps import Sweeps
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
        fps=latest["throughput"],
        checkpoint=latest["sha256"],
        faster=sum(row["ticks_saved"] > 0 for row in courses),
        slower=sum(row["ticks_saved"] < 0 for row in courses),
        policy=policies[-1],
    )
    write_json(out / "summary.json", summary)
    print(summary)
    return batches, policies


def plot(path: Path, batches: list[dict], policies: list[dict]) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.965, top=0.81, bottom=0.115, hspace=0.38)
    ink = "#182d43"
    teal = "#007564"
    blue = "#3058af"
    p = policies[-1]
    delta = p["ticks"] - policies[0]["ticks"]
    saved = policies[0]["frames"] - p["frames"]
    fig.text(0.09, 0.925, "SMB3   /   Time bonus in self-play", weight="bold", fontsize=19, color=ink)
    fig.text(
        0.09,
        0.866,
        f"{p['wins']}/{p['trials']} standard starts cleared  ·  {delta:+,} ticks left  ·  {saved:,} fewer gameplay frames",
        fontsize=12,
        color=teal,
    )
    top.set_title("Mean return per completed MCTS attempt", loc="left", weight="bold", fontsize=11, color=ink)
    x = [r["millions"] for r in batches]
    for key, label, color in [("standard_reward", "Standard", teal), ("mean_reward", "All training starts", blue)]:
        top.plot(x, [r[key] for r in batches], ".-", lw=1.6, label=label, color=color)
    top.legend(ncol=2, loc="lower center", frameon=False)
    top.set_ylim(min(-0.35, min(r["mean_reward"] for r in batches) - 0.07), 1.45)
    bottom.set_title(
        "Total clock ticks left across all standard starts, policy alone",
        loc="left",
        weight="bold",
        fontsize=11,
        color=ink,
    )
    px = [s["millions"] for s in policies]
    py = [s["ticks"] for s in policies]
    bottom.plot(px, py, "o-", lw=2.2, color=teal)
    for n, t in zip(px, py, strict=True):
        bottom.annotate(
            f"{t:,}", (n, t), xytext=(0, 10), textcoords="offset points", ha="center", color=ink, weight="bold"
        )
    bottom.set_ylim(min(py) - max(20, (max(py) - min(py)) * 0.1), max(py) + max(80, (max(py) - min(py)) * 0.3))
    bottom.set_xlabel("Total emulator frames (millions)", color=ink)
    bottom.set_xlim(-12, max(512, x[-1] + 12))
    bottom.set_xticks(range(0, 501, 50))
    for axis in (top, bottom):
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#dce4ec", lw=0.8)
        axis.tick_params(length=0, colors=ink, pad=7)
    fig.savefig(path, dpi=135)
    plt.close(fig)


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
