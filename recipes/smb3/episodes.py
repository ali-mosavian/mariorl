"""Convert sparse, interleaved trial IDs to the dense order consumed by survey training."""

from __future__ import annotations

from pathlib import Path

from smb3.dataset import prioritize


def compact(folder: Path, rows: list[dict]) -> None:
    traces = folder / "traces"
    keys = [r["index"] for r in rows]
    if len(set(keys)) != len(keys) or any(k < 0 for k in keys):
        raise ValueError("Invalid trial identifiers")
    # Moving in ascending order only reuses holes or names that have already moved.
    rows.sort(key=lambda r: r["index"])
    for index, row in enumerate(rows):
        if index != row["index"]:
            (traces / f"{row['index']}.z").rename(traces / f"{index}.z")
            row["index"] = index
    prioritize(rows)
