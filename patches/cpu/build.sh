#!/usr/bin/env bash
# Optional combined build for the nes-py DDQN/PPO paths and the FCEUmm policy.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
py=$(command -v "${PYTHON:-python3.12}")
[[ $py == /* ]] || py="$PWD/$py"
inc=$("$py" -c 'import pybind11; print(pybind11.get_include())')
fast=$(PYTHON="$py" "$here/build-fceumm.sh")
out=$(mktemp -d "$root/build/cpu-run-XXXXXX")
nes="$out/vendor/nes-py"

# Use the public nes-py tag even if the developer's checkout has private commits.
source=https://github.com/ali-mosavian/nes-py.git
if git -C "$root/vendor/nes-py" rev-parse --verify --quiet refs/tags/9.3.1 >/dev/null 2>&1; then
    source="$root/vendor/nes-py"
fi
git -c advice.detachedHead=false clone --quiet --branch 9.3.1 --single-branch "$source" "$nes"
git -C "$nes" apply --index "$here/../nes-py-9.3.1.patch"
make -j"${JOBS:-2}" -C "$nes/nes_py/nes" PYTHON_CMD="$py" PYBIND11_PATH="$inc" TARGET=../emulator.so >&2

gym=${MARIO_GYM_DIR:-}
if [[ -z $gym && -f $root/vendor/gym-super-mario-bros/gym_super_mario_bros/smb_game.py ]]; then
    gym="$root/vendor/gym-super-mario-bros"
fi
if [[ -n $gym ]]; then
    gym=$(cd "$gym" && pwd)
fi
{
    echo '#!/usr/bin/env bash'
    printf 'root=%q\npy=%q\n' "$root" "$py"
    printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$fast:$nes:${gym:+$gym:}$root:$root/scripts"
    echo 'cd "$root"'
    echo 'exec "$py" -P "$@"'
} > "$out/run"
chmod +x "$out/run"
echo "$out/run"
