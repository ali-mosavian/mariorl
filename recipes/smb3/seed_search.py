"""Regenerate supplementary expert routes by searching previously productive seeds, including their failed prefixes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.collect import Trial
from smb3.collect import buttons
from smb3.collect import collect
from smb3.dataset import openings
from smb3.game import rom_path
from smb3.navigation import Navigator
from smb3.traces import Archive


def search(start: Start, recipe: dict, batches: list[dict], folder: Path) -> list[dict]:
    name = start.course.name
    rows = []
    for seed in [*recipe["previous"], recipe["seed"]]:
        cfg = max((item for item in batches if item["seed"] <= seed), key=lambda item: item["seed"])
        trial = Trial(seed, seed, 0, cfg["limit"], cfg["simulations"])
        prefix = b""
        if rows and seed == recipe["seed"]:
            prefix = bytes.fromhex(openings(folder, rows, Counter())[name])
        navigator = Navigator(detours=cfg["detours"]) if cfg["navigate"] else None
        row, payload = collect(start, trial, None, teacher_plans=cfg["plans"], navigator=navigator, opening=prefix)
        (folder / "traces" / f"{seed}.z").write_bytes(payload)
        rows.append(row)
    if row["result"] != "WIN":
        raise RuntimeError(f"No verified clear on {name} with seed {seed}")
    trace = Archive.unpack(payload)
    (folder / f"{name}.{seed}.buttons").write_bytes(buttons(trace.live))
    (folder / f"{name}.{seed}.samples").write_bytes(trace.live.tobytes())
    print(name, seed, row["frames"], len(prefix), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    (args.out / "traces").mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        with run.stage("Supplementary teacher"):
            levels = {level.course.name: level for level in starts()}
            items = [(levels[row["course"]], row, plan["batches"], args.out) for row in plan["search"]]
            groups = run.map(search, items)
            write_json(args.out / "episodes.json", [r for group in groups for r in group])
    finally:
        run.close()


if __name__ == "__main__":
    main()
