"""Policy labels come from firsts. All branches train value and action-conditioned outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mario_single_env import bike

from .branches import Outcome
from .game import CLEAN_BONUS
from .game import PERIOD
from .game import STEERING
from .policy import encode


@dataclass(frozen=True, slots=True)
class Samples:
    x: torch.Tensor
    tiles: torch.Tensor
    context: torch.Tensor
    expert: torch.Tensor
    standard: torch.Tensor
    branches: torch.Tensor
    values: torch.Tensor
    weights: torch.Tensor
    alternatives: torch.Tensor
    counts: dict
    expert_weights: torch.Tensor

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


def samples(paths: list[Path], device: str, *, recovery: bool = False, course: bool = False) -> Samples:
    features = []
    experts = []
    weights_by_race = []
    standard = []
    aux = []
    alternatives = []
    student_runs = student_firsts = 0
    counts = np.zeros(len(Outcome), np.int64)
    offset = 0
    for path in sorted(paths, key=lambda p: p.name):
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
    if not experts:
        raise ValueError("No first-place demonstrations")
    x, tiles, context = (torch.cat(t).to(device) for t in zip(*features, strict=True))
    branches, values, weights = (np.concatenate(a) for a in zip(*aux, strict=True))
    # Equal weight per outcome, then per simulation. A short crash has fewer inputs than a live rollout.
    weights *= len(weights) / (np.count_nonzero(counts) * counts[branches[:, -1]])
    comparisons = np.concatenate(alternatives) if alternatives else np.empty((0, len(STEERING) + 1))
    stats = dict(
        student_runs=student_runs,
        student_firsts=student_firsts,
        comparisons=len(comparisons),
        outcomes={o.name: int(counts[o]) for o in Outcome},
        simulations=int(counts.sum()),
        decisions=len(branches),
        states=len(x),
        firsts=len(experts) + student_firsts,
        imitation_races=len(experts),
        races=len(paths),
    )
    return Samples(
        x,
        tiles,
        context,
        torch.as_tensor(np.concatenate(experts), device=device, dtype=torch.long),
        torch.as_tensor(np.concatenate(standard) if standard else np.empty((0, 3)), device=device, dtype=torch.long),
        torch.from_numpy(branches).to(device),
        torch.from_numpy(values).to(device),
        torch.as_tensor(weights, device=device, dtype=torch.float32),
        torch.as_tensor(comparisons, device=device, dtype=torch.long),
        stats,
        torch.as_tensor(np.concatenate(weights_by_race), device=device),
    )
