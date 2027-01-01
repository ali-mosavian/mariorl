#!/usr/bin/env bash
# Export the historical search implementations, each with its own native binding.
set -euo pipefail

repo=$(git rev-parse --show-toplevel)
destination=${1:?Usage: bash recipes/smb3/prepare.sh NEW_DIRECTORY}
python=${PYTHON:-"$repo/.venv/bin/python"}
mkdir "$destination"
work=$(cd "$destination" && pwd)

build_revision() {
    local revision=$1 target=$2 emulator=vendor/libretro-fceumm pin
    pin=$(git -C "$repo" rev-parse "$revision:$emulator")
    mkdir "$target"
    git -C "$repo" archive "$revision" Makefile mario_rl smb3 recipes vendor | tar -xf - -C "$target"
    mkdir -p "$target/$emulator"
    git -C "$repo/$emulator" archive "$pin" | tar -xf - -C "$target/$emulator"
    make -C "$target" native PYTHON="$python"
}

# The World 1 teacher used horizontal stall detection. The later atlas teacher also tracks vertical motion.
mkdir "$work/world1"
git -C "$repo" archive 93ccf56a9cbf95ba05f9fa69647c9df27dcf9360 smb3 | tar -xf - -C "$work/world1"
build_revision 547f4223810ab9a79435c50d110ebee3b5183235 "$work/original"
build_revision 99945a1de6807ac50fd7ed9f144e28b5aa52ea48 "$work/clock"
