"""Materialize the recorded search cohorts without renumbering their trace keys."""

from __future__ import annotations

import sys
from pathlib import Path

from merge_teacher import link
from recipe_io import PLANS
from recipe_io import read

from mario_rl.runtime import write_json


def materialize(name: str, partitions: dict) -> None:
    config = partitions[name]
    source = Path(config["source"])
    rows = read(source / "episodes.json")
    excluded = set(config.get("exclude_courses", []))
    indices = {r["index"] for r in rows}
    if "include" in config:
        indices = set(config["include"])
    if "remainder" in config:
        indices -= set(partitions[config["remainder"]]["include"])
    keep = [r for r in rows if r["index"] in indices and r["course"] not in excluded]
    if not keep or indices - {r["index"] for r in rows}:
        raise ValueError(f"Incomplete cohort {name}")
    out = Path(name)
    (out / "traces").mkdir(parents=True)
    for row in keep:
        trace = Path("traces") / f"{row['index']}.z"
        link(source / trace, out / trace)
        if row["result"] == "WIN":
            buttons = f"{row['course']}.{row['seed']}.buttons"
            link(source / buttons, out / buttons)
    write_json(out / "episodes.json", keep)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        materialize(name, read(PLANS / "search.json")["partitions"])
