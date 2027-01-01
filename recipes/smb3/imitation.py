"""Train the baseline network on the fixed-frame MCTS teacher."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from jobs import checkpoint
from jobs import run
from recipe_io import PLANS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--collected", action="store_true", help="Use an already regenerated beam300-data directory")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    os.chdir(args.out)
    if not args.collected:
        run(
            "repeat_teacher.py",
            "--plan",
            PLANS / "teacher-budget.json",
            "--out",
            "beam300-data",
            "--workers",
            args.workers,
        )
    run(
        "smb3.pretrain",
        "--source",
        "beam300-data",
        "--out",
        "beam300-fit",
        "--workers",
        args.workers,
        "--device",
        "cuda",
        "--passes",
        4,
        "--rehearsal",
        7000,
        "--seed",
        800001,
        "--limit",
        12000,
    )
    checkpoint(Path("beam300-fit/policy.pt"))
    run("refine.py", "beam300-fit", "beam300-extra", 12000)
    checkpoint(Path("beam300-extra/policy.pt"))


if __name__ == "__main__":
    main()
