"""Configuration and checkpoint identifiers for the SMB3 experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PLANS = Path(__file__).resolve().parent / "plans"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
