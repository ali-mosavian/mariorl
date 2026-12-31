"""Reuse identical emulator work while retaining independent search nodes and rewards."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .branches import Outcome
from .branches import resolve
from .game import SLOWDOWN
from .game import Action
from .game import Game
from .game import Pace
from .game import buttons
from .game import velocity
from .search import End
from .search import play_inputs
from .search import score_move

HOLD = 4


@dataclass(frozen=True, slots=True)
class Segment:
    state: bytes | None
    ram: np.ndarray
    frames: int
    clean: bool
    drops: int
    rank: int


def run_segment(sim: Game, state: bytes, controls: bytes) -> Segment:
    if state[0] == 0:
        snapshot, ram, frames, clean, drops = sim.bike_segment(state, controls, SLOWDOWN)
        rank = resolve(sim, End.FINISH)[1] if snapshot is None else 0
        return Segment(snapshot, ram, frames, clean, drops, rank)
    sim.load_state(np.frombuffer(state, np.uint8))
    ram = sim.ram_buffer()
    pace = Pace(velocity(ram))
    frames = play_inputs(sim, ram, controls, pace)
    if ram[0x52]:
        last = ram.copy()
        _, rank = resolve(sim, End.FINISH)
        return Segment(None, last, frames, pace.clean, pace.drops, rank)
    return Segment(sim.save_state().tobytes(), ram.copy(), frames, pace.clean, pace.drops, 0)


class Transitions:
    def __init__(self) -> None:
        # Keep a few decisions per race. RAM alone omits beam, CPU and input state.
        self.step = lru_cache(maxsize=384)(run_segment)

    def advance(
        self, sim: Game, state: bytes, action: Action, remaining: int, scroll: int
    ) -> tuple[Segment, float, Outcome, bool]:
        inputs = buttons(action)
        clean = True
        drops = 0
        for offset in range(0, len(inputs), HOLD):
            end = self.step(sim, state, inputs[offset : offset + HOLD])
            clean &= end.clean
            drops += end.drops
            if end.state is None:
                break
            state = end.state
        # Intermediate crashes affect pace, but only the end of the move cuts off a rollout.
        gain, kind = score_move(end.ram, action, remaining, scroll, offset + end.frames)
        if kind == End.FINISH:
            outcome = Outcome.FIRST if end.rank == 1 else Outcome.LOWER
        else:
            outcome = Outcome(kind.value)
        return end, gain - 4 * drops, outcome, clean
