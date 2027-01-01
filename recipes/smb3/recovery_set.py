"""Preserve clean and successful recovery actions before adding verified correction prefixes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from merge_teacher import link
from recipe_io import read

from mario_rl.runtime import write_json
from smb3.traces import SAMPLE


def unique(groups: dict[str, np.ndarray], out: Path) -> None:
    full = np.concatenate(list(groups.values()))
    observations = np.ascontiguousarray(full["state"])
    key = observations.view(f"V{observations.shape[-1]}").reshape(-1)
    _, ix, inverse = np.unique(key, return_index=True, return_inverse=True)
    mask = np.zeros(len(full), dtype=bool)
    mask[ix] = True
    conflicts = full["pad"] != full["pad"][ix[inverse]]
    inventory = []
    start = 0
    for kind, values in groups.items():
        end = start + len(values)
        data = values[mask[start:end]]
        mismatches = int(conflicts[start:end].sum())
        if kind != "correction":
            assert mismatches == 0, (kind, mismatches)
        path = out / (kind + ".samples")
        path.write_bytes(data.tobytes())
        print(kind, len(values), len(data), mismatches)
        inventory.append(
            dict(
                kind=kind,
                file=path.name,
                frames=int(data["frames"].sum()),
                rows=len(data),
                raw=len(values),
                conflicts=mismatches,
            )
        )
        start = end
    write_json(out / "catalog.json", inventory)


def main() -> None:
    base, paired, out = map(Path, sys.argv[1:4])
    length = int(sys.argv[4])
    out.mkdir()
    groups = {}
    standards = read(base / "catalog.json")
    for kind in dict.fromkeys(r["kind"] for r in standards):
        groups[kind] = np.concatenate(
            [np.fromfile(base / r["file"], dtype=SAMPLE) for r in standards if r["kind"] == kind]
        )
    examples = read(paired / "outcomes.json")
    for kind in ["retained", "correction"]:
        records = [
            np.fromfile(paired / r["file"], dtype=SAMPLE, count=length if kind == "correction" else -1)
            for r in examples
            if r.get("kind") == kind
        ]
        groups[kind] = np.concatenate(records)
    unique(groups, out)
    protected = Path(sys.argv[5])
    protected.mkdir()
    inventory = [r for r in read(out / "catalog.json") if r["kind"] != "correction"]
    for r in inventory:
        link(out / r["file"], protected / r["file"])
    write_json(protected / "catalog.json", inventory)


if __name__ == "__main__":
    main()
