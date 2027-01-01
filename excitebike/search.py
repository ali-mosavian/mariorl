"""Short-horizon UCT teacher. All simulated states come from the running FCEUmm instance."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from mario_single_env import bike
from mario_single_env.bike import End

from .game import STEERING
from .game import Action
from .game import Game
from .game import Pace
from .game import buttons

HORIZON = bike.teacher_depth
SIMULATIONS = bike.simulations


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


PADS = b"".join(buttons((pad, steer)) for pad in (1, 2) for steer in range(len(STEERING)))
PENALTIES = np.array([penalty(i) for i in range(len(STEERING))], np.float64)


def search(env: Game, rng: random.Random, simulations: int = SIMULATIONS) -> tuple[Action, list[Branch]]:
    action, branches = bike.teacher(env, PADS, PENALTIES, rng.choice, simulations)
    return action, [Branch(*branch) for branch in branches]
