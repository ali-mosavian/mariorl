"""Collect an initial 100M frames, then train in blocks of ten short feedback rounds."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
from batches import update
from distributed import Hub
from jobs import checkpoint
from jobs import run
from recipe_io import PLANS
from recipe_io import read

from mario_rl.runtime import write_json
from mario_rl.transport import connection
from mario_rl.transport import connection_args
from smb3.pretrain import catalog


def first(hub: Hub, workers: int) -> Path:
    source = Path("R1-data")
    actor = Path("../beam300-extra/policy.pt")
    hub.begin(0, source, actor)
    stats = hub.complete()
    shutil.copyfile("../beam300-data/catalog.json", source / "catalog.json")
    write_json(source / "summary.json", dict(**stats, plans=[read(source / "plan.json")]))
    run(
        "smb3.pretrain",
        "--source",
        source,
        "--out",
        "R1-fit",
        "--actor",
        actor,
        "--experts",
        "../beam300-fit",
        "--workers",
        workers,
        "--seed",
        4200001,
        "--device",
        "cuda",
        "--passes",
        1,
        "--rehearsal",
        3500,
        "--limit",
        12000,
    )
    run("refine.py", "R1-fit", "R1-polished", 8000)
    return Path("R1-polished/policy.pt")


def train(hub: Hub, workers: int) -> None:
    actor = first(hub, workers)
    checkpoint(actor)
    schedule = hub.schedule
    period = schedule["period"]
    if len(schedule["steps"]) * period != len(schedule["rates"]):
        raise ValueError("Training cycles and collection budgets disagree")
    for turn in range(len(schedule["rates"])):
        folder = Path("short") / f"v{turn + 1:02}"
        hub.begin(turn + 1, folder, actor)
        hub.complete()
        actor = update(folder, actor, schedule["value_seed"] + turn, workers)
        if (turn + 1) % period == 0:
            torch.cuda.empty_cache()
            cycle = turn // period
            run("fit_block.py", cycle + 2, schedule["steps"][cycle])
            actor = Path(f"R{cycle + 2}-fit/policy.pt")
            checkpoint(actor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    connection_args(parser)
    parser.add_argument("--bind", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    endpoint = connection(args.bind, args.port, args.key_file)
    args.out.mkdir(exist_ok=True, parents=True)
    os.chdir(args.out)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    schedule = read(PLANS / "batches.json")
    levels = catalog(Path("../beam300-data"))
    with Hub(*endpoint, schedule, levels, len(schedule["rates"])).online() as hub:
        train(hub, args.workers)


if __name__ == "__main__":
    main()
