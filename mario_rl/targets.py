"""Fit one decision per distinguishable observation. Campaign and practice wins take priority."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .demos import compatible
from .demos import inputs
from .replay import x_positions
from .rewards import FINISH
from .rewards import returns


@dataclass(slots=True)
class Targets:
    state: torch.Tensor
    past: torch.Tensor
    actions: torch.Tensor
    value: torch.Tensor
    accepted: int
    skipped: int
    added: int

    @classmethod
    def load(cls, paths: list[Path], extra: list[Path], device: str) -> Targets:
        known = {}
        rows = []
        skipped = added = 0
        for i, path in enumerate(paths + extra):
            with np.load(path) as data:
                level = tuple(data["level"])
                ram = data["ram"]
                actions = data["actions"].tobytes()
            fixed = known.setdefault(level, {})
            state, past, keys = inputs(ram, actions)
            # Compute returns along the original route before selecting individual decisions.
            row = (state, past, np.frombuffer(actions, np.uint8), returns(x_positions(ram), True) / FINISH)
            if i < len(paths):
                if not compatible(keys, actions, fixed):
                    raise ValueError(f"Conflicting actions from {path}")
                rows.append(row)
                continue
            # A different move at the fork must not erase the new states reached after it.
            keep = []
            for t, key in enumerate(keys):
                if key not in fixed:
                    fixed[key] = actions[t]
                    keep.append(t)
            if keep:
                rows.append(tuple(column[keep] for column in row))
                added += len(keep)
            else:
                skipped += 1
        if not rows:
            raise ValueError("No verified wins")
        state, past, actions, value = (
            torch.as_tensor(np.concatenate(a), device=device) for a in zip(*rows, strict=True)
        )
        return cls(state, past, actions.long(), value, len(rows), skipped, added)
