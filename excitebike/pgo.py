"""Build the local FCEUmm worker with GCC profile feedback from real Excitebike searches."""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory


def exercise() -> None:
    from .game import COURSES
    from .game import Race
    from .game import buttons
    from .game import start
    from .search import search

    rng = random.Random(10001)
    trace = hashlib.sha256()
    for mode, track in COURSES:
        env = start(mode, track)
        if os.getenv("NROM_JIT") == "1" and not env.nrom_jit_active:
            raise RuntimeError("The requested NROM JIT was unavailable")
        race = Race(env, render=True)
        for _ in range(3):
            action, branches = search(env, rng)
            race.play(buttons(action))
            trace.update(race.ram)
            trace.update(str(branches).encode())
    print(trace.hexdigest())


def optimize(out: Path, workers: int) -> None:
    root = Path(__file__).resolve().parents[1]
    wrapper = root / "vendor/fceumm-env"
    core = root / "vendor/libretro-fceumm"
    if not (core / "Makefile.common").exists():
        raise FileNotFoundError("Run git submodule update --init first")
    out.mkdir(parents=True, exist_ok=True)
    name = "mario_single_env" + sysconfig.get_config_var("EXT_SUFFIX")
    binary = out / name
    stamp = out / ".nrom-jit"
    mode = str(int(os.getenv("NROM_JIT") == "1"))
    deps = [Path(__file__), wrapper / "Makefile", core / "Makefile.common"]
    for folder in (wrapper / "src", core / "src"):
        deps.extend(p for p in folder.rglob("*") if p.suffix in (".h", ".cpp", ".c"))
    if (
        binary.exists()
        and stamp.is_file()
        and stamp.read_text() == mode
        and binary.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in deps)
    ):
        return
    with TemporaryDirectory(dir=out) as directory:
        work = Path(directory).resolve()
        counters = work / "counters"
        counters.mkdir()
        obj = work / "obj"
        lib = work / name
        command = [
            "make",
            "-C",
            str(wrapper),
            "-s",
            f"-j{workers}",
            f"PYTHON_CMD={sys.executable}",
            f"BUILD_DIR={obj}",
            f"SINGLE_MARIO_TARGET={lib}",
            "CXX=g++",
        ]

        def build(flags: str) -> bytes:
            subprocess.run([*command, f"CC=gcc {flags}", f"LDFLAGS_EXTRA={flags}"], check=True)
            return subprocess.check_output(
                [sys.executable, "-m", "excitebike.pgo", "--exercise"],
                cwd=root,
                env=dict(os.environ, PYTHONPATH=str(work)),
            )

        expected = build(f"-fprofile-generate={counters} -fprofile-update=single")
        if not any(counters.rglob("*x6502.gcda")):
            raise RuntimeError("Missing GCC profile for the CPU interpreter")
        # GCC identifies counter files by object path. Rebuild only C objects at those same paths.
        (obj / "core").rename(work / "instrumented")
        lib.unlink()
        actual = build(f"-fprofile-use={counters} -fprofile-correction -fprofile-partial-training")
        if expected != actual:
            raise RuntimeError("Optimized core changed a search result")
        stamp.unlink(missing_ok=True)
        lib.replace(binary)
        stamp.write_text(mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--out", type=Path)
    modes.add_argument("--exercise", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.exercise:
        exercise()
    else:
        optimize(args.out, args.workers)


if __name__ == "__main__":
    main()
