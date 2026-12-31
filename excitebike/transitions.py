"""Reuse identical emulator work while retaining independent search nodes and rewards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from mario_single_env import bike

from .branches import Outcome
from .branches import resolve
from .game import SLOWDOWN
from .game import Action
from .game import Game
from .game import Pace
from .game import buttons
from .game import velocity
from .search import End
from .search import penalty
from .search import play_inputs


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
        rank = finish_rank(sim) if snapshot is None else 0
        return Segment(snapshot, ram, frames, clean, drops, rank)
    sim.load_state(np.frombuffer(state, np.uint8))
    ram = sim.ram_buffer()
    pace = Pace(velocity(ram))
    frames = play_inputs(sim, ram, controls, pace)
    if ram[0x52]:
        last = ram.copy()
        rank = finish_rank(sim)
        return Segment(None, last, frames, pace.clean, pace.drops, rank)
    return Segment(sim.save_state().tobytes(), ram.copy(), frames, pace.clean, pace.drops, 0)


def finish_rank(sim: Game) -> int:
    return resolve(sim, End.FINISH)[1]


class Transitions:
    def __init__(self) -> None:
        self.sim: Game | None = None

    def native(self, sim: Game) -> bike.Simulator:
        if self.sim is not sim:
            self.segments = bike.Simulator(sim, SLOWDOWN, finish_rank, run_segment)
            self.sim = sim
        return self.segments

    def advance(
        self, sim: Game, state: bytes, action: Action, remaining: int, scroll: int
    ) -> tuple[Segment, float, Outcome, bool]:
        last, rank, gain, end, clean = self.native(sim).play(
            state, buttons(action), penalty(action[1]), remaining, scroll
        )
        return Segment(*last, rank), gain, Outcome(end), clean
