"""Short-horizon UCT teacher. All simulated states come from the running FCEUmm instance."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from dataclasses import field

import numpy as np
from mario_single_env import bike
from mario_single_env.bike import End

from .game import STEERING
from .game import Action
from .game import Game
from .game import Pace
from .game import buttons

HORIZON = 5
SIMULATIONS = bike.simulations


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
        explore = bike.exploration * math.sqrt(math.log(self.visits))
        return max(self.children, key=lambda n: n.total / n.visits + explore / math.sqrt(n.visits))


@dataclass(frozen=True, slots=True)
class Branch:
    path: tuple[Action, ...]
    depth: int
    score: float
    end: End


def score_leaf(reward: float, ram: np.ndarray, end: End) -> float:
    return bike.score(reward, ram, end == End.FINISH)


def throttle(r: np.ndarray) -> int:
    return bike.throttle(r)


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


def penalty(steer: int) -> float:
    direction, duration = STEERING[steer]
    return 6 + duration * 0.1 if direction else 0.0


def score_move(r: np.ndarray, action: Action, remaining: int, scroll: int, frames: int) -> tuple[float, End]:
    gain, end = bike.score_move(r, penalty(action[1]), remaining, scroll, frames)
    return gain, End(end)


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
            score = score_leaf(reward, r, end)
            branches.append(Branch(path, len(node.path), score, end))
            for parent in visited:
                parent.visits += 1
                parent.total += score
                parent.best = max(parent.best, score)
        # Deterministic game. A bad exploratory descendant needn't veto a safe line.
        return max(root.children, key=lambda n: n.best).path[0], branches
    finally:
        env.load_state(root.state)
