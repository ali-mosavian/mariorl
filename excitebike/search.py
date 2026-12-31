"""Short-horizon UCT teacher. All simulated states come from the running FCEUmm instance."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from dataclasses import field
from enum import IntEnum

import numpy as np

from .game import PERIOD
from .game import STEERING
from .game import Action
from .game import Game
from .game import Pace
from .game import buttons
from .game import velocity

HORIZON = 5
SIMULATIONS = 16


class End(IntEnum):
    LIVE = 0
    CRASH = 1
    OVERHEAT = 2
    FINISH = 3


@dataclass(slots=True)
class Node:
    state: np.ndarray
    path: tuple[Action, ...] = ()
    reward: float = 0
    end: End = End.LIVE
    children: list[Node] = field(default_factory=list)
    visits: int = 0
    total: float = 0
    best: float = -math.inf

    def select(self) -> Node:
        explore = 18 * math.sqrt(math.log(self.visits))
        return max(self.children, key=lambda n: n.total / n.visits + explore / math.sqrt(n.visits))


@dataclass(frozen=True, slots=True)
class Branch:
    path: tuple[Action, ...]
    depth: int
    score: float
    end: End


def speed(r: np.ndarray) -> float:
    return velocity(r) / 256


def throttle(r: np.ndarray) -> int:
    heat = int(r[0x3B6])
    return 2 if not r[0xB0] and heat < 30 and (heat < 25 or speed(r) < 3) else 1


def advance(env: Game, r: np.ndarray, action: Action, remaining: int, pace: Pace | None = None) -> tuple[float, End]:
    scroll = int(r[0x12])
    frames = play_inputs(env, r, buttons(action), pace)
    return score_move(r, action, remaining, scroll, frames)


def play_inputs(env: Game, r: np.ndarray, inputs: bytes, pace: Pace | None) -> int:
    for frame, pad in enumerate(inputs, 1):
        env.step_raw(pad)
        if pace is not None:
            pace.observe(r)
        if r[0x52]:
            return frame
    return len(inputs)


def score_move(r: np.ndarray, action: Action, remaining: int, scroll: int, frames: int) -> tuple[float, End]:
    direction, duration = STEERING[action[1]]
    penalty = 6 + duration * 0.1 if direction else 0
    if r[0x52]:
        # Value time saved through the rest of the common horizon.
        return ((int(r[0x12]) - scroll) & 255) + (remaining * PERIOD - frames) * 3.25 - penalty, End.FINISH
    gain = ((int(r[0x12]) - scroll) & 255) - penalty
    if r[0x98] or r[0x9C]:
        return gain - 110, End.CRASH
    if r[0x3E0]:
        return gain - 110, End.OVERHEAT
    return gain, End.LIVE


def search(env: Game, rng: random.Random, simulations: int = SIMULATIONS) -> tuple[Action, list[Branch]]:
    r = env.ram_buffer()
    root = Node(env.save_state())
    branches = []
    try:
        for _ in range(simulations):
            node = root
            visited = [node]
            while not node.end and len(node.path) < HORIZON:
                if len(node.children) < len(STEERING):
                    break
                node = node.select()
                visited.append(node)
            env.load_state(node.state)
            if not node.end and len(node.path) < HORIZON:
                # Cover all opening strokes. Below the root, explore a random untried correction.
                if node is root or not node.children:
                    steer = len(node.children)
                else:
                    used = {child.path[-1][1] for child in node.children}
                    steer = rng.choice([i for i in range(len(STEERING)) if i not in used])
                action = (throttle(r), steer)
                gain, end = advance(env, r, action, HORIZON - len(node.path))
                child = Node(env.save_state(), (*node.path, action), node.reward + gain, end)
                node.children.append(child)
                visited.append(child)
                node = child
            path, reward, end = node.path, node.reward, node.end
            while not end and len(path) < HORIZON:
                action = (throttle(r), 0)
                gain, end = advance(env, r, action, HORIZON - len(path))
                path = (*path, action)
                reward += gain
            score = reward + 23 * (3.25 if end == End.FINISH else speed(r))
            branches.append(Branch(path, len(node.path), score, end))
            for parent in visited:
                parent.visits += 1
                parent.total += score
                parent.best = max(parent.best, score)
        # Deterministic game. A bad exploratory descendant needn't veto a safe line.
        return max(root.children, key=lambda n: n.best).path[0], branches
    finally:
        env.load_state(root.state)
