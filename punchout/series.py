"""Join verified teacher batches into one continuous sequence from power-on."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np


@dataclass(frozen=True, slots=True)
class Episode:
    folder: Path
    row: dict

    @property
    def path(self) -> Path:
        return self.folder / f"{self.row['seed']}.npz"

    @property
    def won(self) -> bool:
        return self.row["result"] == "WON"


def episodes(folders: list[Path]) -> list[Episode]:
    found = [Episode(folder, row) for folder in folders for row in json.loads((folder / "episodes.json").read_bytes())]
    keys = {(e.row["opponent"], e.row["seed"]) for e in found}
    if not found or len(keys) != len(found):
        raise ValueError("Expected distinct teacher attempts")
    return sorted(found, key=lambda e: (e.row["opponent"], e.row["seed"]))


def champion(attempts: list[Episode]) -> Episode:
    choices = (e for e in attempts if e.won and not e.row["delay"])
    if selected := min(choices, key=lambda e: (e.row["frames"], e.row["seed"]), default=None):
        return selected
    raise ValueError("No verified win at the bell")


def campaign(data: list[Episode]) -> tuple[list[Episode], bytes]:
    route = []
    pads = b""
    for idx, (opponent, group) in enumerate(groupby(data, key=lambda e: e.row["opponent"])):
        rounds = list(group)
        openings = {(folder / "opening.bin").read_bytes() for folder in {e.folder for e in rounds}}
        if opponent != idx or len(openings) != 1 or not (opening := openings.pop()).startswith(pads):
            raise ValueError(f"Different or disconnected openings for opponent {opponent}")
        winner = champion(rounds)
        with np.load(winner.path) as trace:
            pads = opening + trace["controls"].tobytes()
        route.append(winner)
    return route, pads
