"""Run one experiment stage with the current Python and a separate CUDA context."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from recipe_io import digest

LOCAL = Path(__file__).resolve().parent


def run(target: str, *args: object) -> None:
    program = [str(LOCAL / target)] if target.endswith(".py") else ["-m", target]
    command = [sys.executable, "-u", *program, *map(str, args)]
    begin = time.monotonic()
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)
    print(f"{target} took {time.monotonic() - begin:.1f}s", flush=True)


def checkpoint(path: Path) -> str:
    fingerprint = digest(path)
    print(f"Checkpoint {path} {fingerprint}", flush=True)
    return fingerprint
