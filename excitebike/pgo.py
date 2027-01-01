"""Build the local FCEUmm worker with profile feedback from real Excitebike searches."""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


def exercise() -> None:
    from mario_single_env import cpu_jit

    from .game import COURSES
    from .game import Race
    from .game import buttons
    from .game import start
    from .search import search

    rng = random.Random(10001)
    trace = hashlib.sha256()
    for mode, track in COURSES:
        env = start(mode, track)
        if cpu_jit and not env.jit_active:
            raise RuntimeError("The requested CPU JIT was unavailable")
        race = Race(env, render=True)
        for _ in range(3):
            action, branches = search(env, rng)
            race.play(buttons(action))
            trace.update(race.ram)
            trace.update(str(branches).encode())
    print(trace.hexdigest())


@dataclass(frozen=True, slots=True)
class Profile:
    cc: str
    cxx: str
    generate: str
    feedback: Callable[[], str]


def gcc_profile(folder: Path) -> Profile:
    def feedback() -> str:
        if not any(folder.rglob("*x6502.gcda")):
            raise RuntimeError("Missing GCC profile for the CPU interpreter")
        return f"-fprofile-use={folder} -fprofile-correction -fprofile-partial-training"

    return Profile("gcc", "g++", f"-fprofile-generate={folder} -fprofile-update=single", feedback)


def apple_profile(folder: Path) -> Profile:
    raw = folder / "core.profraw"
    merged = folder / "core.profdata"

    def feedback() -> str:
        tool = ["xcrun", "llvm-profdata"]
        subprocess.run([*tool, "merge", str(raw), "-o", str(merged)], check=True)
        counters = subprocess.check_output([*tool, "show", "--function=X6502_Run", str(merged)])
        if b"X6502_Run:" not in counters:
            raise RuntimeError("Missing Clang profile for the CPU interpreter")
        return f"-fprofile-instr-use={merged}"

    return Profile("clang", "clang++", f"-fprofile-instr-generate={raw}", feedback)


def optimize(out: Path, workers: int) -> None:
    root = Path(__file__).resolve().parents[1]
    wrapper = root / "vendor/fceumm-env"
    core = root / "vendor/libretro-fceumm"
    if not (core / "Makefile.common").exists():
        raise FileNotFoundError("Run git submodule update --init first")
    out.mkdir(parents=True, exist_ok=True)
    name = "mario_single_env" + sysconfig.get_config_var("EXT_SUFFIX")
    binary = out / name
    stamp = out / ".cpu-jit"
    mode = subprocess.check_output(
        ["make", "--no-print-directory", "-sC", str(wrapper), f"PYTHON_CMD={sys.executable}", "jit-mode"], text=True
    ).strip()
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
        profile = (apple_profile if sys.platform == "darwin" else gcc_profile)(counters)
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
            f"CC={profile.cc}",
            f"CXX={profile.cxx}",
        ]

        def build(flags: str) -> bytes:
            subprocess.run([*command, f"PROFILE_FLAGS={flags}"], check=True)
            return subprocess.check_output(
                [sys.executable, "-m", "excitebike.pgo", "--exercise"],
                cwd=root,
                env=dict(os.environ, PYTHONPATH=str(work)),
            )

        expected = build(profile.generate)
        flags = profile.feedback()
        # GCC identifies counter files by object path. Rebuild only C objects at those same paths.
        (obj / "core").rename(work / "instrumented")
        lib.unlink()
        actual = build(flags)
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
