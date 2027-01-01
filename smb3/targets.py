"""Preserve every search visit. Only rendered clears can supply imitation targets."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mario_rl.outcomes import Result

from .game import BUTTONS
from .moves import CHUNK
from .search import DEPTH
from .traces import Archive

ACTIONS = np.full(256, -1, np.int16)
ACTIONS[list(BUTTONS)] = np.arange(len(BUTTONS))


@dataclass(frozen=True, slots=True)
class Branches:
    steps: np.ndarray
    step: np.ndarray
    outcome: np.ndarray
    score: np.ndarray
    weight: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_archive(cls, data: Archive) -> Branches:
        step, visit = data.paths()
        lengths = np.bincount(visit, minlength=len(data.visits))
        if not len(lengths) or not lengths.all():
            raise ValueError("A visit is missing its path")
        labels = data.visits["outcome"]
        return cls(
            data.steps,
            step.astype(np.int32),
            labels[visit],
            data.visits["score"][visit],
            1.0 / lengths[visit].astype(np.float32),
            np.bincount(labels, minlength=len(Result)),
        )

    @classmethod
    def combine(cls, parts: list[Branches]) -> Branches:
        counts = np.sum([p.counts for p in parts], axis=0)
        offsets = np.cumsum([0, *(len(p.steps) for p in parts[:-1])])
        step = np.concatenate([p.step + offset for p, offset in zip(parts, offsets, strict=True)])
        outcome = np.concatenate([p.outcome for p in parts])
        weight = np.concatenate([p.weight for p in parts])
        # Each present outcome gets equal mass, then each visit, then each step within a visit.
        weight *= len(step) / (np.count_nonzero(counts) * counts[outcome])
        return cls(
            np.concatenate([p.steps for p in parts]),
            step,
            outcome,
            np.concatenate([p.score for p in parts]),
            weight,
            counts,
        )


def primary(row: dict) -> bool:
    return row.get("campaign", False) or row.get("primary", False)


@dataclass(frozen=True, slots=True)
class Experts:
    steps: np.ndarray
    campaign: int
    routes: int
    rehearsal: int
    covered: frozenset[tuple[str, int]]

    def save(self, folder: Path) -> None:
        np.savez_compressed(
            folder / "experts.npz",
            steps=self.steps,
            campaign=self.campaign,
            routes=self.routes,
            rehearsal=self.rehearsal,
            covered=json.dumps(sorted(self.covered)),
        )

    @classmethod
    def load(cls, folder: Path) -> Experts:
        with np.load(folder / "experts.npz", allow_pickle=False) as data:
            keys = frozenset((course, delay) for course, delay in json.loads(str(data["covered"])))
            routes = int(data["routes"]) if "routes" in data else int(data["rehearsal"])
            return cls(data["steps"], int(data["campaign"]), routes, int(data["rehearsal"]), keys)

    @classmethod
    def merge(cls, fixed: Experts | None, winners: list[tuple[dict, np.ndarray]]) -> Experts:
        campaign, representatives, repairs, other = [], [], [], []
        seen = set()
        if fixed is not None:
            campaign.append(fixed.steps[: fixed.campaign])
            representatives.append(fixed.steps[fixed.campaign : fixed.routes])
            repairs.append(fixed.steps[fixed.routes : fixed.rehearsal])
            other.append(fixed.steps[fixed.rehearsal :])
            seen.update(fixed.covered)
        for row, data in sorted(winners, key=lambda pair: not primary(pair[0])):
            if row.get("changed"):
                # The forced decision has been removed. Rehearse one search horizon of
                # recovery without marking the unperturbed start as demonstrated.
                index = row["mistake"]
                repairs.append(data[index : index + CHUNK * DEPTH])
                other.append(data)
                continue
            key = row["course"], row["delay"]
            if primary(row):
                campaign.append(data)
            elif key in seen:
                other.append(data)
            else:
                representatives.append(data)
            seen.add(key)
        if not campaign:
            raise ValueError("Missing verified campaign")
        count = sum(map(len, campaign))
        routes = count + sum(map(len, representatives))
        limit = routes + sum(map(len, repairs))
        samples = np.concatenate(campaign + representatives + repairs + other)
        # Exact observation conflicts keep the earlier verified action. All distinct recoveries survive.
        states = np.ascontiguousarray(samples["state"])
        keys = states.view(np.dtype((np.void, states.shape[1]))).ravel()
        _, first = np.unique(keys, return_index=True)
        boundaries = (int((first < stop).sum()) for stop in (count, routes, limit))
        return cls(samples[np.sort(first)], *boundaries, frozenset(seen))


def read_trace(folder: Path, row: dict) -> Archive:
    data = Archive.unpack((folder / "traces" / f"{row['index']}.z").read_bytes())
    data.check(row)
    return data


def expert_steps(row: dict, live: np.ndarray) -> np.ndarray:
    if row["result"] != Result.WIN.name:
        return live[:0]
    if row.get("changed"):
        return np.delete(live, row["mistake"])
    return live


def demonstrations(
    folder: Path, workers: int, *, feedback: list[Branches] | None = None
) -> list[tuple[dict, np.ndarray]]:
    rows = json.loads((folder / "episodes.json").read_text())
    if feedback is None:
        rows = [r for r in rows if r["result"] == Result.WIN.name]
    if not rows:
        return []
    rows.sort(key=lambda r: (r.get("changed", False), r["frames"], r["index"]))
    winners = []
    with ThreadPoolExecutor(min(workers, len(rows))) as pool:
        for row, data in zip(rows, pool.map(lambda row: read_trace(folder, row), rows), strict=True):
            if feedback is not None:
                feedback.append(Branches.from_archive(data))
            samples = expert_steps(row, data.live)
            if len(samples):
                winners.append((row, samples))
    return winners


def prepare(folder: Path, workers: int, fixed: Experts | None = None) -> tuple[Branches, Experts]:
    parts = []
    winners = demonstrations(folder, workers, feedback=parts)
    if not parts:
        raise ValueError(f"No recorded rollouts in {folder}")
    return Branches.combine(parts), Experts.merge(fixed, winners)
