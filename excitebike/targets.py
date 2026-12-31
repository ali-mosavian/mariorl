"""Policy labels come from firsts. All branches train value and action-conditioned outcomes."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import fields
from functools import partial
from pathlib import Path

import numpy as np
import torch
from mario_single_env import bike

from mario_rl.runtime import Run

from .branches import Outcome
from .game import CLEAN_BONUS
from .game import PERIOD
from .game import STEERING
from .policy import encode


@dataclass(frozen=True, slots=True)
class _Tensors:
    x: torch.Tensor
    tiles: torch.Tensor
    context: torch.Tensor
    expert: torch.Tensor
    standard: torch.Tensor
    branches: torch.Tensor
    values: torch.Tensor
    weights: torch.Tensor
    alternatives: torch.Tensor
    expert_weights: torch.Tensor


@dataclass(frozen=True, slots=True)
class Partition(_Tensors):
    outcomes: np.ndarray
    imitation_races: int
    student_runs: int
    student_firsts: int


@dataclass(frozen=True, slots=True)
class Samples(_Tensors):
    counts: dict

    def inputs(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The tile vocabulary fits in a byte. Use the narrowest indices supported by Embedding.
        return self.x[obs], self.tiles[obs].int()


def labels(
    indices: np.ndarray, trace: np.ndarray, outcomes: np.ndarray, values: np.ndarray, offset: int
) -> tuple[np.ndarray, ...]:
    row, sim, step = np.nonzero(indices >= 0)
    lengths = (indices >= 0).sum(axis=2)
    if not np.all(lengths) or not np.array_equal(indices >= 0, trace["inputs"][:, :, :, 0] != 0):
        raise ValueError("Missing simulation inputs")
    obs = indices[row, sim, step] + offset
    action = trace["inputs"][row, sim, step]
    end = outcomes[row, sim]
    remaining = indices.shape[-1] - step
    targets = values[row, sim, step] / ((remaining * PERIOD + bike.coast) * bike.finish_speed)
    targets = np.where(end == Outcome.CUTOFF, targets, np.where(end == Outcome.FIRST, 1.0, -1.0))
    if "clean_first" in trace.dtype.names:
        if np.any(trace["clean_first"] & (outcomes != Outcome.FIRST)):
            raise ValueError("A nonwinner received a clean first bonus")
        targets += CLEAN_BONUS * trace["clean_first"][row, sim]
    branches = np.column_stack((obs, action, remaining, lengths[row, sim] - step, end)).astype(np.int32)
    return branches, targets.astype(np.float32), 1 / lengths[row, sim]


def unsafe_actions(roots: np.ndarray, trace: np.ndarray, outcomes: np.ndarray, *, horizon: int = 2) -> np.ndarray:
    # Each opening gets one rollout with neutral steering thereafter, before UCT revisits an action.
    n = len(STEERING)
    trials = trace["inputs"][:, :n]
    if trials.shape[1] != n or not (trials[:, :, 0, 1] == np.arange(n)).all() or trials[:, :, 1:, 1].any():
        raise ValueError("Unmatched steering alternatives")
    bad = (outcomes[:, :n] == Outcome.CRASH) & ((trials[:, :, :, 0] != 0).sum(axis=2) <= horizon)
    useful = bad.any(1) & ~bad.all(1)
    return np.column_stack((roots, bad))[useful]


def race_context(states: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(encode(states)[2])


def _actions(rows: list[np.ndarray], width: int = 3) -> torch.Tensor:
    if not rows:
        return torch.empty((0, width), dtype=torch.long)
    return torch.as_tensor(np.concatenate(rows), dtype=torch.long)


def read_partition(paths: list[Path], recovery: bool, course: bool) -> Partition:
    features = []
    experts = []
    weights_by_race = []
    standard = []
    aux = []
    alternatives = []
    student_runs = student_firsts = 0
    counts = np.zeros(len(Outcome), np.int64)
    offset = 0
    for path in paths:
        with np.load(path) as demo, np.load(path.parents[1] / "branches" / path.name) as b:
            states, indices, outcomes = b["states"], b["indices"], b["outcomes"]
            roots = indices[:, 0, 0]
            student = "selected" in demo
            observations = demo["ram"][demo["selected"]] if student else demo["ram"]
            student_runs += int(student)
            student_firsts += int(student and int(demo["rank"]) == 1)
            if not np.array_equal(states[roots], observations):
                raise ValueError("The training observations do not match the replay")
            if not student and int(demo["rank"]) == 1:
                eligible = ~demo.get("forced", np.zeros(len(roots), bool))
                eligible &= ~demo.get("explored", np.zeros(len(roots), bool))
                experts.append(np.column_stack((roots + offset, demo["actions"]))[eligible])
                weights_by_race.append(np.full(len(experts[-1]), float(demo.get("reward", 1.0)), dtype=np.float32))
                if "explored" not in demo and path.stem.split("-")[1] == "0":
                    standard.append(experts[-1])
            counts += np.bincount(outcomes.ravel(), minlength=len(Outcome))
            trace = demo["trace"]
            if recovery:
                alternatives.append(unsafe_actions(roots + offset, trace, outcomes))
            aux.append(labels(indices, trace, outcomes, b["values"], offset))
        x, tiles, context = map(torch.from_numpy, encode(states, course=course))
        features.append((x, tiles.byte(), context))
        offset += len(states)
    x, tiles, context = (torch.cat(t) for t in zip(*features, strict=True))
    branches, values, weights = (torch.from_numpy(np.concatenate(a)) for a in zip(*aux, strict=True))
    return Partition(
        x=x,
        tiles=tiles,
        context=context,
        expert=_actions(experts),
        standard=_actions(standard),
        branches=branches,
        values=values,
        weights=weights,
        alternatives=_actions(alternatives, len(STEERING) + 1),
        expert_weights=torch.from_numpy(np.concatenate(weights_by_race))
        if weights_by_race
        else torch.empty(0, dtype=torch.float32),
        outcomes=counts,
        imitation_races=len(experts),
        student_runs=student_runs,
        student_firsts=student_firsts,
    )


def _for_transfer[T](prepare: Callable[[list[T]], Partition], group: list[T], budget: int | None) -> Partition | None:
    part = prepare(group)
    if budget is not None and sum(getattr(part, field.name).nbytes for field in fields(_Tensors)) > budget:
        return None
    return part


def _join(parts: list[torch.Tensor], device: str) -> torch.Tensor:
    if len(parts) == 1:
        return parts[0].to(device)
    if device == "cpu":
        return torch.cat(parts)
    # Copy directly into the final buffer. A second full batch would add several GB to peak memory.
    first = parts[0]
    dest = torch.empty((sum(map(len, parts)), *first.shape[1:]), dtype=first.dtype, device=device)
    start = 0
    for part in parts:
        dest[start : start + len(part)].copy_(part, non_blocking=True)
        start += len(part)
    return dest


def merge_partitions(parts: list[Partition], device: str, races: int) -> Samples:
    winners = sum(p.imitation_races for p in parts)
    if not winners:
        raise ValueError("No first-place demonstrations")
    counts = np.sum([p.outcomes for p in parts], axis=0)
    decisions = sum(len(p.branches) for p in parts)
    offset = 0
    for part in parts:
        if offset:
            for rows in (part.expert, part.standard, part.branches, part.alternatives):
                rows[:, 0] += offset
        offset += len(part.x)
        # Balance outcomes over the whole training group, including partitions with no wins.
        weights = part.weights.numpy()
        weights *= decisions / (np.count_nonzero(counts) * counts[part.branches.numpy()[:, -1]])
    student_firsts = sum(p.student_firsts for p in parts)
    stats = dict(
        student_runs=sum(p.student_runs for p in parts),
        student_firsts=student_firsts,
        comparisons=sum(len(p.alternatives) for p in parts),
        outcomes={o.name: int(counts[o]) for o in Outcome},
        simulations=int(counts.sum()),
        decisions=decisions,
        states=offset,
        firsts=winners + student_firsts,
        imitation_races=winners,
        races=races,
    )
    data = {field.name: _join([getattr(p, field.name) for p in parts], device) for field in fields(_Tensors)}
    data["weights"] = data["weights"].float()
    return Samples(**data, counts=stats)


def samples(
    paths: list[Path], device: str, *, recovery: bool = False, course: bool = False, run: Run | None = None
) -> Samples:
    prepare = partial(read_partition, recovery=recovery, course=course)
    parts = partitions(sorted(paths, key=lambda p: p.name), prepare, run)
    return merge_partitions(parts, device, len(paths))


def partitions[T](ordered: list[T], prepare: Callable[[list[T]], Partition], run: Run | None) -> list[Partition]:
    n = len(ordered)
    workers = min(n, run.workers) if run is not None else 1
    if not n:
        raise ValueError("No first-place demonstrations")
    if run is not None and workers > 1:
        # PyTorch transfers CPU tensors through shared memory. Reserve a page per tensor for rounding.
        try:
            space = os.statvfs("/dev/shm")
            budget = (space.f_bavail // workers - len(fields(_Tensors))) * space.f_frsize
        except FileNotFoundError:
            budget = None
        # Contiguous slices and ordered results preserve the sample order used by seeded training.
        groups = (ordered[i * n // workers : (i + 1) * n // workers] for i in range(workers))
        jobs = ((prepare, group, budget) for group in groups)
        parts = [part for part in run.map(_for_transfer, jobs) if part is not None]
        if len(parts) == workers:
            return parts
        del parts
    return [prepare(ordered)]
