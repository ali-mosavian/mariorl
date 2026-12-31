#!/usr/bin/env bash
# Switching NROM_JIT reused the previous PGO binary or mixed incompatible CPU layouts.
# Run on Linux x86-64 with PYTHON and EXCITEBIKE_ROM set.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${PYTHON:-$PWD/.venv/bin/python}"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
for target in bike-pgo native; do
    lib="$build"
    if [[ "$target" == bike-pgo ]]; then lib="$build/bike-pgo"; fi
    for jit in 1 0 1; do
        make -s "$target" BUILD="$build" PYTHON="$python" NROM_JIT="$jit"
        PYTHONPATH="$lib" "$python" - "$target" "$jit" <<'PY'
import os
import sys

from mario_single_env import MarioSingleEnv

target, mode = sys.argv[1:]
env = MarioSingleEnv(os.environ["EXCITEBIKE_ROM"])
for _ in range(10):
    env.step_raw(0)
assert env.nrom_jit_active == bool(int(mode)), f"{target} ignored NROM_JIT={mode}"
print(f"{target} NROM_JIT={mode} passed")
PY
    done
done
