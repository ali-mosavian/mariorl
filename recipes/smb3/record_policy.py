"""Record the deterministic standard starts used to validate an intermediate policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from recipe_io import digest
from recipe_io import read
from verify import decisions_for
from verify import from_power
from verify import play

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.game import rom_path
from smb3.pretrain import catalog


def record(folder: Path, campaign: bool, workers: int) -> None:
    source = Path("../beam300-data")
    model = folder / "policy.pt"
    fingerprint = digest(model)
    config = folder / "config.json"
    if not config.exists():
        write_json(config, dict(limit=12000, source=str(source)))
    limit = read(config)["limit"]
    levels = catalog(source)
    run = Run(folder, workers, rom_path)
    try:
        with run.stage("Greedy checkpoint"):
            rows = run.map(play, [(model, level, limit, False) for level in levels])
        choices = decisions_for(rows)
        if any(r["result"] != "WIN" for r in rows):
            raise RuntimeError("The policy must clear every standard start")
        reference = folder / "zero.json"
        if reference.exists() and rows != read(reference):
            raise RuntimeError("Rendered greedy results changed")
        write_json(reference, rows)
        write_json(folder / "catalog.json", read(source / "catalog.json"))
        write_json(folder / "decisions.json", choices)
        if campaign:
            with run.stage("One life from power-on"):
                write_json(folder / "power-on.json", from_power(model, False))
        if digest(model) != fingerprint:
            raise RuntimeError("Policy changed during evaluation")
        print(folder, fingerprint, len(rows), "verified starts")
    finally:
        run.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--campaign", action="store_true")
    record(**vars(parser.parse_args()))
