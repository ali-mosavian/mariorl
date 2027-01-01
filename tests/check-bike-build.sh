#!/usr/bin/env bash
# Switching CPU_JIT reused the previous PGO binary or mixed incompatible CPU layouts.
# Run on Linux x86-64 or macOS arm64 with PYTHON and EXCITEBIKE_ROM set.
set -euo pipefail
cd "$(dirname "$0")/.."
python="${PYTHON:-$PWD/.venv/bin/python}"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
reference=
unset CPU_JIT NROM_JIT
mode() { make -sC vendor/fceumm-env PYTHON_CMD="$python" jit-mode "$@"; }
[[ "$(mode)" == 1 && "$(mode NROM_JIT=0)" == 0 && "$(mode CPU_JIT=0 NROM_JIT=1)" == 0 ]]
for target in bike-pgo native; do
    lib="$build"
    if [[ "$target" == bike-pgo ]]; then lib="$build/bike-pgo"; fi
    for jit in 1 0 1; do
        make -s "$target" BUILD="$build" PYTHON="$python" CPU_JIT="$jit"
        PYTHONPATH="$lib" "$python" - "$target" "$jit" <<'PY'
import os
import sys

from mario_single_env import MarioSingleEnv, cpu_jit

target, mode = sys.argv[1:]
env = MarioSingleEnv(os.environ["EXCITEBIKE_ROM"])
for _ in range(10):
    env.step_raw(0)
assert env.jit_active == env.nrom_jit_active == cpu_jit == bool(int(mode)), f"{target} ignored CPU_JIT={mode}"
print(f"{target} CPU_JIT={mode} passed")
PY
        digest=$(PYTHONPATH="$lib" CPU_JIT="$jit" "$python" -m excitebike.pgo --exercise)
        if [[ -z "$digest" || "${reference:-$digest}" != "$digest" ]]; then
            echo "Search changed with $target CPU_JIT=$jit" >&2
            exit 1
        fi
        reference="$digest"
    done
done
