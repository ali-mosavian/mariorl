"""Identify the cartridge before interpreting any RAM addresses."""

import hashlib
import os
from pathlib import Path


def checked_rom(variable: str, expected: str) -> str:
    path = Path(os.environ.get(variable, "")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Set {variable} to the path of your NES file")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Different ROM ({digest}). Expected {expected}")
    return str(path.resolve())
