"""Hash decoded emulator trajectories in a stable field order."""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smb3.traces import Archive


def fingerprint(path: Path) -> tuple[str, ...]:
    trace = Archive.unpack(path.read_bytes())
    return tuple(
        hashlib.sha256(array.tobytes()).hexdigest() for array in (trace.edges, trace.steps, trace.visits, trace.live)
    )


def catalog(folder: Path, seed: int | None = None) -> dict:
    entries = json.loads((folder / "episodes.json").read_text())
    indices = [str(row["index"] if seed is None else row["seed"] - seed) for row in entries]
    if len(set(indices)) != len(entries):
        raise ValueError("Repeated identifier")
    paths = [folder / "traces" / f"{row['index']}.z" for row in entries]
    with ThreadPoolExecutor(5) as pool:
        return dict(zip(indices, pool.map(fingerprint, paths), strict=True))


if __name__ == "__main__":
    data = catalog(Path(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else None)
    Path(sys.argv[2]).write_text(json.dumps(data))
    print(len(data), hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest())
