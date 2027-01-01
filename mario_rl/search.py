"""Short-horizon PUCT. A proposal is a sequence of button presses, not a button."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
from mario_single_env import mario as native

from .game import LEVELS
from .game import Game
from .game import Level
from .game import start
from .policy import Policy
from .rewards import continuation
from .trajectories import Snapshot
from .trajectories import Trace
from .trajectories import moving

WIDTH = native.width
DEPTH = native.depth
CHUNK = native.chunk
SIMULATIONS = native.simulations


def burst(ram: np.ndarray, rng: random.Random, previous: int) -> tuple[int, int]:
    if ram[0x74E] == 0:
        return rng.choice((3, 3, 3, 4, 4, 4, 2, 0, 5)), rng.randint(1, 6)
    if rng.random() < 0.1:
        return 3, rng.randint(10, 36)
    if rng.random() < 0.14:
        return rng.choice((0, 1, 2, 5, 6)), rng.randint(1, 6)
    if previous in (2, 4, 5) and rng.random() < 0.88:
        return 3, rng.randint(1, 5)
    if rng.random() < 0.75:
        return 4, rng.randint(3, 13)
    return 3, rng.randint(1, 7)


def reward(anchor: Snapshot, end: Snapshot) -> float:
    if end.done:
        return 1.0 if end.won else -1.0
    if end.room != anchor.room:
        return 0.8
    return math.tanh((end.x - anchor.x) / 200.0)


@dataclass(slots=True)
class Rollouts:
    anchor: Snapshot
    seed: int
    turn: int
    policy: Policy | None
    use_value: bool
    random_state: np.random.RandomState
    priors: np.ndarray

    def draw(self, tried: tuple[int, ...] | None = None) -> int:
        probs = self.priors
        if tried is not None:
            mask = probs.copy()
            mask[list(tried)] = 0
            probs = mask / mask.sum()
        return int(self.random_state.choice(WIDTH, p=probs))

    def rng(self, path: tuple[int, ...]) -> random.Random:
        return random.Random(f"{self.seed}/{self.turn}/{path}")

    def score(self, end: Snapshot) -> float:
        if self.use_value and not end.done:
            assert self.policy is not None
            estimate = self.policy.value(end.ram, end.actions)
            return continuation(estimate, end.x, len(end.actions) - len(self.anchor.actions))
        return reward(self.anchor, end)

    def waiting(self, first: Snapshot) -> bool:
        prefix = len(self.anchor.actions)
        return prefix < 192 and not any(first.actions[prefix:])

    def moving(self, end: Snapshot) -> bool:
        return moving(self.anchor, end)


def plan_chunk(
    env: Game,
    trace: Trace,
    anchor: Snapshot,
    seed: int,
    turn: int,
    policy: Policy | None = None,
    stalled: int = 0,
    *,
    use_value: bool = False,
) -> Snapshot | None:
    if use_value and policy is None:
        raise ValueError("Value search requires a policy")
    rng = np.random.RandomState((seed * 65537 + turn) & 0xFFFFFFFF)
    probs = np.full(WIDTH, 1 / WIDTH)
    if policy is not None:
        probs *= 1 - 0.7
        probs[0] += 0.7
    rollouts = Rollouts(anchor, seed, turn, policy, use_value, rng, probs)
    return native.plan(env, trace, anchor, rollouts, burst, stalled)


def explore(level: Level, trace: Trace) -> bytes:
    env = start(level)
    seed = 42 + LEVELS.index(level)
    route = [Snapshot.take(env, b"", level)]
    stalled = rewinds = 0
    for turn in range(4096 // SIMULATIONS):
        anchor = route[-1]
        result = plan_chunk(env, trace, anchor, seed, turn)
        if result is not None:
            if result.won:
                return result.actions
            route.append(result)
            stalled = 0 if result.room != anchor.room or result.x > anchor.x + 8 else stalled + 1
        if result is None or stalled >= 6:
            # Back up before the obstacle, not just into the blocked suffix.
            route = route[: max(1, len(route) - stalled - 2 - rewinds % 5)]
            rewinds += 1
            stalled = 0
    return b""
