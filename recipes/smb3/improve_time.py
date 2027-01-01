"""Distil higher-reward MCTS runs and accept only strictly better independent greedy play."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from live_fit import train as fit_routes
from near_margin import train
from recipe_io import PLANS
from recipe_io import digest
from recipe_io import read
from time_eval import evaluate
from time_routes import baseline_rows
from time_routes import faster
from time_routes import select

from mario_rl.runtime import write_json


def improves(before: dict[str, dict], after: list[dict], *, break_ties: bool = True) -> bool:
    if len(before) != len(after) or {r["course"] for r in after} != set(before):
        return False
    if not all(
        r["result"] == "WIN"
        and r["time_left"] >= before[r["course"]]["time_left"]
        and r["frames"] <= before[r["course"]]["frames"]
        for r in after
    ):
        return False
    return any(faster(r, before[r["course"]], break_ties) for r in after)


def improve(actor: Path, turn: int, out: Path, workers: int) -> None:
    schedule = read(Path("run.json"))["schedule"]
    base = Path("../zero")
    previous = [p for p in Path(".").glob("policy-*/selection.json") if int(p.parent.name.split("-")[-1]) < turn]
    if previous:
        latest = max(previous, key=lambda p: int(p.parent.name.split("-")[-1]))
        base = Path(read(latest)["evaluation"])
    out.mkdir()
    before = baseline_rows(base)
    folders = [Path(f"v{i:02}") for i in range(1, turn + 1)]
    data = out / "data"
    settings = read(PLANS / "distill.json")
    waits = "sweep" in schedule or len(previous) >= settings["direct_only"]
    break_ties = "sweep" in schedule or len(previous) >= settings["strict_ticks"]
    choices = select(folders, base, Path("../anchors"), data, waits=waits, break_ties=break_ties)
    chosen = actor
    evaluation = base
    if choices:
        torch.set_num_threads(1)
        torch.manual_seed(schedule["value_seed"] + turn)
        fit = out / "fit"
        warm = out / "rehearsal"
        fit_routes(actor, data, warm, **settings["rehearsal"])
        train(warm / "candidate.pt", data, fit, **settings["margin"])
        proposal = fit / "candidate.pt"
        rows = evaluate(proposal, out / "trial", workers, schedule)
        if (fit / "policy.pt").exists() and improves(before, rows, break_ties=break_ties):
            chosen = proposal
            evaluation = out / "trial"
    shutil.copyfile(chosen, out / "policy.pt")
    status = dict(
        accepted=chosen != actor,
        include_waits=waits,
        break_ties=break_ties,
        prior=digest(actor),
        sha256=digest(chosen),
        evaluation=str(evaluation),
        scores=read(evaluation / "summary.json"),
    )
    write_json(out / "selection.json", status)
    print("Policy decision", status, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--turn", type=int, required=True)
    parser.add_argument("--workers", type=int, default=32)
    improve(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
