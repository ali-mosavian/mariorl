"""Join non-overlapping teacher streams in seed order, independent of worker completion time."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from recipe_io import PLANS
from recipe_io import read
from repeat_teacher import finalize

from mario_rl.runtime import write_json


def check_stream(rows: list[dict], slot: int, plan: dict) -> None:
    slots = len(plan["frames"])
    for turn, row in enumerate(rows):
        if row["seed"] != plan["settings"]["seed"] + slot + turn * slots:
            raise ValueError(f"Unordered stream {slot}")
        if row.get("interrupted") and turn + 1 != len(rows):
            raise ValueError(f"Stream {slot} continued after a physical cutoff")
    if sum(r["used"] for r in rows) != plan["frames"][slot]:
        raise ValueError(f"Frame counts do not match for stream {slot}")


def link(source: Path, dest: Path) -> None:
    if source.stat().st_dev == dest.parent.stat().st_dev:
        os.link(source, dest)
    else:
        shutil.copyfile(source, dest)


def combine(sources: list[Path], out: Path, plan: dict) -> None:
    traces = out / "traces"
    traces.mkdir(parents=True)
    records = {}
    catalog = read(sources[0] / "catalog.json")
    for folder in sources:
        if read(folder / "catalog.json") != catalog:
            raise ValueError("Different ROM or course entries")
        schedule = read(folder / "budget.json")
        if schedule["plan"] != plan:
            raise ValueError("Different teacher schedule")
        for slot in range(*schedule["streams"]):
            if slot in records:
                raise ValueError("Overlapping streams")
            rows = read(folder / f"stream-{slot}.json")
            check_stream(rows, slot, plan)
            for row in rows:
                if row["index"] != row["seed"] - plan["settings"]["seed"]:
                    raise ValueError("Trace key does not match the seed")
                name = f"{row['index']}.z"
                link(folder / "traces" / name, traces / name)
            records[slot] = rows
    if set(records) != set(range(len(plan["frames"]))):
        raise ValueError("Incomplete teacher schedule")
    write_json(out / "catalog.json", catalog)
    finalize(out, catalog, list(records.values()), plan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    combine(args.sources, args.out, read(PLANS / "teacher-budget.json"))


if __name__ == "__main__":
    main()
