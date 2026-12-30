"""Expand only the simulated continuation. A dead end does not condemn its entire route."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .policy import observe
from .rewards import DEATH
from .rewards import DISCOUNT
from .rewards import FINISH
from .rewards import failure_return
from .runtime import Run
from .trajectories import Result


def histories(offset: np.ndarray, past: np.ndarray, actions: np.ndarray) -> np.ndarray:
    # Each edge starts with its actual parent history, never its neighbour in the file.
    buttons = np.roll(actions, 1)
    buttons[offset[:-1]] = past
    return buttons


def occurrences(leaf: np.ndarray, parent: np.ndarray, offset: np.ndarray, span: np.ndarray) -> tuple[np.ndarray, ...]:
    edge = leaf
    ids = np.arange(len(leaf))
    remaining = span
    rows = []
    while len(edge):
        if np.any(edge < 0):
            raise ValueError("Simulation extends past its root")
        first = offset[edge]
        length = offset[edge + 1] - first
        if np.any(length <= 0) or np.any(length > remaining):
            raise ValueError("Corrupt search edge")
        ends = length.cumsum()
        positions = np.arange(ends[-1])
        index = np.repeat(first + length - ends, length) + positions
        distance = np.repeat(ends + span[ids] - remaining, length) - positions
        rows.append((index, np.repeat(ids, length), distance))
        continuing = remaining > length
        if np.any(continuing != (parent[edge] >= 0)):
            raise ValueError("Simulation length does not match the path from the root")
        remaining = (remaining - length)[continuing]
        ids = ids[continuing]
        edge = parent[edge[continuing]]
    ix, simulation, steps = (np.concatenate(cols) for cols in zip(*rows, strict=True))
    if len(ix) != span.sum() or np.bincount(ix, minlength=int(offset[-1])).min() < 1:
        raise ValueError("A branch was dropped")
    return ix, simulation, steps


def x_positions(ram: np.ndarray) -> np.ndarray:
    return ram[:, 0x6D].astype(np.int16) * 256 + ram[:, 0x86]


def expand(path: Path, dest: Path) -> dict:
    with np.load(path) as data:
        offset = data["offset"]
        span = data["span"]
        result = data["result"]
        actions = data["actions"]
        ix, simulation, steps = occurrences(data["leaf"], data["parent"], offset, span)
        past = histories(offset, data["past"], actions)
        ram = data["delta"]
        np.bitwise_xor.accumulate(ram, axis=0, out=ram)
    outcome = result[simulation]
    # The value loss is masked for nonterminal results. There is no guessed reward for a timeout.
    target = failure_return(x_positions(ram)[ix].astype(np.float32))
    won = outcome == Result.WIN
    target[won] += (FINISH - DEATH) * DISCOUNT ** (steps[won] - 1)
    np.savez(
        dest,
        state=observe(ram, past),
        past=past,
        actions=actions,
        ix=ix.astype(np.int32),
        outcome=outcome,
        target=target / FINISH,
        near=steps <= 30,
        weight=(1 / span[simulation]).astype(np.float32),
    )
    return dict(
        rollouts=np.bincount(result, minlength=len(Result)),
        samples=np.bincount(outcome, minlength=len(Result)),
        unique=len(actions),
    )


@dataclass(slots=True)
class Branches:
    state: torch.Tensor
    past: torch.Tensor
    actions: torch.Tensor
    ix: torch.Tensor
    outcome: torch.Tensor
    target: torch.Tensor
    near: torch.Tensor
    weight: torch.Tensor
    counts: dict

    @classmethod
    def load(cls, run: Run, files: list[Path], device: str) -> Branches:
        if not files:
            raise ValueError("No search data")
        with TemporaryDirectory(dir=run.out) as temp:
            paths = [Path(temp) / f"{i}.npz" for i in range(len(files))]
            stats = run.map(expand, zip(files, paths, strict=True))
            totals = {key: np.sum([r[key] for r in stats], axis=0) for key in stats[0]}
            count = int(totals["unique"])
            length = int(totals["samples"].sum())
            tensors = {}
            node = row = 0
            for path, stat in zip(paths, stats, strict=True):
                with np.load(path) as data:
                    for key in data.files:
                        x = torch.from_numpy(data[key])
                        if key == "ix":
                            x += node
                        start, n = (node, count) if key in ("state", "past", "actions") else (row, length)
                        if key not in tensors:
                            tensors[key] = torch.empty((n, *x.shape[1:]), dtype=x.dtype, device=device)
                        tensors[key][start : start + len(x)].copy_(x)
                path.unlink()
                node += stat["unique"]
                row += int(stat["samples"].sum())
        counts = {
            key: {kind.name.lower(): int(totals[key][kind]) for kind in Result} for key in ("rollouts", "samples")
        }
        counts["unique_decisions"] = count
        # Every simulation has unit mass, regardless of length. Every observed class has equal total mass.
        present = int(np.count_nonzero(totals["rollouts"]))
        factor = length / (present * np.maximum(totals["rollouts"], 1))
        tensors["weight"] *= torch.as_tensor(factor, dtype=torch.float32, device=device)[tensors["outcome"].long()]
        return cls(**tensors, counts=counts)
