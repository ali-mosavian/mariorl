"""Evaluate feedback on a full life. Only the evaluator sees the intervention schedule."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mario_rl.core.reward_plot import RETURN_LABEL
from mario_rl.core.reward_plot import RewardPlot
from mario_rl.environment.fceumm import LEVELS
from mario_rl.models.reaction import MOTION_FIELDS
from mario_rl.models.reaction import responses
from mario_rl.training.interventions import read_schedule
from mario_rl.training.recovery_data import campaign
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import evaluate
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv
from mario_rl.training.recovery_protocol import TESTS
from mario_rl.training.recovery_protocol import independent
from mario_rl.training.recovery_protocol import validate
from scripts.evaluate_recovery import compare
from scripts.recovery_self_play import record


def check_feedback(rows: list[dict], ref: list[dict]) -> dict:
    result = compare(ref, rows)
    if result["identical_prefix"] != result["original_changes"]:
        raise ValueError("The controller diverged before the intended input was changed")
    for original, actual in zip(ref, rows, strict=True):
        if (*original["level"], original["delay"]) != (*actual["level"], actual["delay"]):
            raise ValueError("Inconsistent start order")
        if not original["changed"] and (
            original["controls_sha256"] != actual["controls_sha256"] or original["ram"] != actual["ram"]
        ):
            raise ValueError("A controller without feedback diverged from the teacher")
        # A change on the terminal decision cannot be observed by the next decision.
        visible = original["changed"] and original["requested"] + 1 < len(original["actions"])
        if actual["mismatches"] != int(visible) or actual["responses"] > actual["mismatches"]:
            raise ValueError("Controller feedback disagrees with the live inputs")
    return {**result, "responses": sum(row["responses"] for row in rows)}


def run(parent: Path, protocol: Path, dest: Path, variants: list[Path], workers: int, audit: bool) -> None:
    torch.set_num_threads(1)
    cfg = validate(parent, protocol)
    dest.mkdir(parents=True, exist_ok=True)
    issued = dest / "issued.json"
    save(issued, {"fields": MOTION_FIELDS, "teacher": cfg["parent"], "responses": {}})
    policies = [issued, *variants]
    names = [p.stem for p in policies]
    if len(set(names)) != len(names) or "baseline" in names:
        raise ValueError("Expected distinct policy names")
    chart = RewardPlot(
        dest / "memory.rewards.png",
        "Controller memory on development starts",
        xlabel="Feedback stage",
        ylabel=RETURN_LABEL,
        detail="0 = pretrained policy. 1 = command history. Later stages add learned responses.",
        index="stage",
        seconds=0,
    )
    development = read_schedule(protocol / "development.json")
    original = evaluate(parent, development, protocol / "baseline/development", workers)
    stats = []
    record(chart, 0, original)
    for i, policy in enumerate(policies, 1):
        print("Checking", policy.stem, flush=True)
        rows = evaluate(parent, development, dest / policy.stem / "development", workers, memory=policy)
        stats.append({"stage": i, "name": policy.stem, "sha256": digest(policy), **check_feedback(rows, original)})
        record(chart, i, rows)
        write_csv(dest / "development.csv", stats)
    if not audit:
        return
    control = max(stats, key=lambda r: r["clears"])
    chosen = next(p for p in policies if p.stem == control["name"])
    fixed = dest / "selection.json"
    recordset = {"teacher": cfg["parent"], "stages": stats, "selected": control}
    if fixed.exists() and read(fixed) != recordset:
        raise ValueError("Frozen comparison changed")
    save(fixed, recordset)
    participants = list(dict.fromkeys([issued, chosen]))
    for p in participants:
        folder = dest / p.stem
        standard = evaluate(parent, independent([0]), folder / "standard", workers, memory=p)
        file = folder / "campaign.json"
        if not file.exists():
            rows = campaign(parent, 0, True, responses=responses(read(p)))
            save(file, {"teacher": cfg["parent"], "responses": digest(p), "rows": rows})
        game = read(file)
        if game["teacher"] != cfg["parent"] or game["responses"] != digest(p):
            raise ValueError("Campaign checkpoint mismatch")
        if len(game["rows"]) != len(LEVELS) or not all(
            r["clear"] and not r["mismatches"] for r in standard + game["rows"]
        ):
            raise ValueError("Failed the standard starts or the one-life game")
    totals = []
    for group in (*TESTS, "heldout", "far"):
        jobs = (
            read_schedule(protocol / f"{group}.json")
            if group in TESTS
            else independent(cfg["clean" if group == "heldout" else "far"])
        )
        ref = evaluate(parent, jobs, protocol / "baseline" / group, workers)
        totals.append({"name": "baseline", "test": group, **compare(ref, ref), "responses": 0})
        for p in participants:
            print("Testing", p.stem, group, flush=True)
            rows = evaluate(parent, jobs, dest / p.stem / group, workers, memory=p)
            totals.append({"name": p.stem, "test": group, **check_feedback(rows, ref)})
            write_csv(dest / "greedy.csv", totals)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("responses", type=Path, nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--audit", action="store_true", help="Freeze on development clears and evaluate against issued commands alone"
    )
    args = parser.parse_args()
    run(args.pretrained, args.protocol, args.output, args.responses, args.workers, args.audit)


if __name__ == "__main__":
    main()
