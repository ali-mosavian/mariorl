"""Audit a frozen self-play round, including paired recovery from identical emulator states."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mario_rl.training.guided_audit import guided
from mario_rl.training.interventions import read_schedule
from mario_rl.training.recovery_eval import by_level
from mario_rl.training.recovery_eval import evaluate
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv
from mario_rl.training.recovery_protocol import TESTS
from mario_rl.training.recovery_protocol import independent
from mario_rl.training.recovery_protocol import validate
from scripts.recovery_self_play import active
from scripts.recovery_self_play import location


def compare(reference: list[dict], rows: list[dict]) -> dict:
    def key(r: dict) -> tuple:
        return (*r["level"], r["delay"], r["requested"])

    baseline = {key(r): r for r in reference}
    if set(baseline) != {key(r) for r in rows} or len(baseline) != len(rows) or len(reference) != len(rows):
        raise ValueError("Runs were scored on different trials")
    started = [r for r in rows if r["requested"] >= 0 and r["intended"] >= 0]
    if any((b := baseline[key(r)])["intended"] >= 0 and r["forced"] != b["forced"] for r in started):
        raise ValueError("Different intervention attempted")
    eligible = [r for r in rows if baseline[key(r)]["changed"]]
    identical = [
        r
        for r in eligible
        if r["changed"] and r["actions"][: r["requested"] + 1] == baseline[key(r)]["actions"][: r["requested"] + 1]
    ]
    levels = by_level(rows)
    return {
        **levels[-1],
        "any": sum(r["clears"] > 0 for r in levels[:-1]),
        "perfect": sum(r["clears"] == r["attempts"] for r in levels[:-1]),
        "rescued": sum(r["clear"] and not baseline[key(r)]["clear"] for r in rows),
        "lost": sum(not r["clear"] and baseline[key(r)]["clear"] for r in rows),
        "original_changes": len(eligible),
        "on_original_changes": sum(r["clear"] for r in eligible),
        "identical_prefix": len(identical),
        "recovered_identical": sum(r["clear"] for r in identical),
        "original_recovered_identical": sum(baseline[key(r)]["clear"] for r in identical),
    }


def audit(
    parent: Path, folder: Path, number: int, workers: int, search: bool, forecast: bool = False, tracking: bool = False
) -> None:
    torch.set_num_threads(1)
    cfg = validate(parent, folder)
    stage = folder / f"round-{number:03d}"
    result = read(stage / "selection.json")
    participants = {"baseline": parent}
    dirs = {"baseline": folder / "baseline"}
    for record in [*result["candidates"], result["selected"]]:
        if record["round"] == 0:
            continue
        name = f"{record['arm']}-{record['round']:03d}"
        participants[name] = active(parent, folder, record)
        dirs[name] = location(folder, record)
    out = folder / f"audit-{number:03d}"
    out.mkdir(exist_ok=True, parents=True)
    save(out / "selection.json", result)
    totals = []
    for group in (*TESTS, "heldout", "far"):
        jobs = (
            read_schedule(folder / f"{group}.json")
            if group in TESTS
            else independent(cfg["clean" if group == "heldout" else "far"])
        )
        reference = None
        for name, path in participants.items():
            print(name, group, flush=True)
            rows = evaluate(path, jobs, dirs[name] / group, workers)
            if reference is None:
                reference = rows
            totals.append({"name": name, "test": group, **compare(reference, rows)})
            write_csv(out / "greedy.csv", totals)
    if search:
        results = {}
        for name, path in participants.items():
            for uniform in [False, True] if name.startswith("risk-") else [False]:
                tag = name + ("-policy-prior" if uniform else "")
                dest = dirs[name] / ("policy-prior" if uniform else "guided")
                summary = guided(path, dest, dirs["baseline"] / "forced.json", workers, cfg["seed"], uniform=uniform)
                results[tag] = summary
                if any(
                    (r["roots_sha256"], r["simulations"]) != (summary["roots_sha256"], summary["simulations"])
                    for r in results.values()
                ):
                    raise ValueError("Search did not use identical snapshots and budgets")
                save(out / "guided.json", results)
    if forecast or tracking:
        mode = "tracking-search" if tracking else "motion-search"
        plans = {}
        for name, path in participants.items():
            plans[name] = guided(
                path,
                dirs[name] / mode,
                dirs["baseline"] / "forced.json",
                workers,
                cfg["seed"],
                forecast=True,
                tracking=tracking,
            )
            compare_to = results["baseline"] if search else plans["baseline"]
            if plans[name]["roots_sha256"] != compare_to["roots_sha256"]:
                raise ValueError("Motion search used different initial snapshots")
            save(out / (mode + ".json"), plans)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("number", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--guided", action="store_true", help="Also run 16 simulations from each original changed-control snapshot"
    )
    parser.add_argument(
        "--forecast", action="store_true", help="Measure the extra clean rollout and motion probes separately"
    )
    parser.add_argument(
        "--tracking", action="store_true", help="Run forecasts with the pre-input snapshot used in moving self-play"
    )
    args = parser.parse_args()
    audit(args.pretrained, args.experiment, args.number, args.workers, args.guided, args.forecast, args.tracking)


if __name__ == "__main__":
    main()
