#!/usr/bin/env bash
# Print just the import directory. Each build has its own objects and headers.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
py=$(command -v "${PYTHON:-python3.12}")
[[ $py == /* ]] || py="$PWD/$py"
"$py" -c 'import pybind11'

cd "$root"
core=vendor/libretro-fceumm
revision=$(git rev-parse ":$core")
# An existing developer checkout can be on another branch. Use the recorded
# commit without changing that checkout or copying uncommitted source.
if ! git -C "$core" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git submodule update --init -- "$core" >&2
fi
mkdir -p build
out=$(mktemp -d "$root/build/fceumm-XXXXXX")
mkdir -p "$out/$core"
git -C "$core" archive "$revision" Makefile.common src | tar -xf - -C "$out/$core"
printf '%s\n' "$revision" > "$out/revision"
tar --exclude='*.o' --exclude='*.so' -cf - vendor/fceumm-env/Makefile vendor/fceumm-env/src | tar -xf - -C "$out"
if ! make -j"${JOBS:-2}" -C "$out/vendor/fceumm-env" PYTHON_CMD="$py" single_mario > "$out/build.log" 2>&1; then
    cat "$out/build.log" >&2
    exit 1
fi

# Workers spawned by a running job must keep using its original extension.
"$py" - "$(basename "$out")/vendor/fceumm-env" <<'PYLINK'
import os
import sys

try:
    os.symlink(sys.argv[1], "build/fceumm-headless")
except FileExistsError:
    pass
PYLINK
echo "$out/vendor/fceumm-env"
