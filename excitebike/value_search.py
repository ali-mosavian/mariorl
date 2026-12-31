"""Run one policy-guided decision and record its simulations and exploration."""

from __future__ import annotations

import math
import random

import numpy as np
from mario_single_env import bike

from .branches import Outcome
from .game import LIMIT
from .game import PERIOD
from .game import STEERING
from .game import Action
from .game import Game
from .game import buttons
from .game import finish_reward
from .inference import DEPTH as DEPTH
from .inference import Actor
from .inference import actor as actor
from .search import penalty
from .transitions import Transitions

WIDTH = len(STEERING)
VALUE_SCALE = 36.0
EXPLORE = 0.045
PADS = b"".join(buttons((pad, steer)) for pad in (1, 2) for steer in range(WIDTH))
PENALTIES = np.array([penalty(i) for i in range(WIDTH)], np.float64)


class Ledger(bike.Ledger):
    def __init__(self, depth: int = DEPTH) -> None:
        n = math.ceil(LIMIT / PERIOD)
        super().__init__(n, depth)
        self.transitions = Transitions()
        self.recommended = np.zeros(n, np.uint8)
        self.policy = np.zeros(n, np.uint8)


def value_reversals(trace: np.ndarray, outcomes: np.ndarray, choices: np.ndarray) -> np.ndarray:
    raw = np.where(outcomes == Outcome.CUTOFF, trace["score"], trace["utility"])
    # Compare actions on the same visited paths. An action can reach the same best score on a later visit.
    actions = trace["inputs"][:, :, 0, 1]
    peaks = np.full((len(trace), WIDTH), -np.inf)
    utilities = peaks.copy()
    rows = np.arange(len(trace))
    np.maximum.at(peaks, (rows[:, None], actions), raw)
    np.maximum.at(utilities, (rows[:, None], actions), trace["utility"])
    tied = peaks >= peaks.max(1, keepdims=True) - 1e-4
    other = np.where(tied, utilities, -np.inf).max(1)
    return ~tied[rows, choices] & (utilities[rows, choices] > other + 1e-4)


def decide(
    env: Game, sim: Game, model: Actor, rng: random.Random, log: Ledger, step: int, *, clean: bool, explore: bool = True
) -> tuple[Action, bool]:
    state = (
        env.search_state()
        if hasattr(sim, "bike_segment") and hasattr(env, "search_state")
        else env.save_state().tobytes()
    )
    ram = env.ram_buffer()
    pad, prior = model.prior(ram)
    log.policy[step] = prior.argmax()
    if explore:
        noise = np.array([rng.gammavariate(0.3, 1) for _ in STEERING])
        prior = 0.80 * prior + 0.20 * noise / noise.sum()

    peaks = log.transitions.native(sim).search(
        PADS,
        PENALTIES,
        state,
        ram,
        clean,
        pad,
        prior,
        rng.choice,
        model.batch,
        VALUE_SCALE,
        finish_reward(1, False),
        finish_reward(1, True),
        log,
        step,
    )
    best = max(range(WIDTH), key=peaks.__getitem__)
    log.recommended[step] = best
    if explore and rng.random() < EXPLORE:
        choices = [a for a, peak in enumerate(peaks) if a != best and peak >= peaks[best] - 18]
        if choices:
            return (pad, rng.choice(choices)), True
    return (pad, best), False
