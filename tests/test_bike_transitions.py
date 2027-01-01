"""Shared button prefixes must not cost duplicate emulator frames or merge MCTS visits."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pytest

from excitebike.branches import resolve
from excitebike.game import STEERING
from excitebike.game import Game
from excitebike.game import Pace
from excitebike.game import Race
from excitebike.game import buttons
from excitebike.game import rom_path
from excitebike.game import start
from excitebike.game import velocity
from excitebike.search import SIMULATIONS
from excitebike.search import advance
from excitebike.transitions import Transitions
from excitebike.value_search import Ledger
from excitebike.value_search import actor
from excitebike.value_search import decide

pytestmark = pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")


class CountPrefixes:
    def __init__(self) -> None:
        self.env = Game(rom_path())
        self.save_state = self.env.save_state
        self.ram_buffer = self.env.ram_buffer
        self.prefixes: set[tuple[bytes, bytes]] = set()
        self.calls = 0

    def load_state(self, snapshot: np.ndarray) -> None:
        self.snapshot = bytes(snapshot)
        self.pads = bytearray()
        self.env.load_state(snapshot)

    def step_raw(self, pad: int) -> None:
        self.pads.append(pad)
        self.calls += 1
        if len(self.pads) == 4:
            key = self.snapshot, bytes(self.pads)
            if key in self.prefixes:
                pytest.fail("A shared four-frame steering prefix ran twice from the same full NES snapshot")
            self.prefixes.add(key)
        self.env.step_raw(pad)


def test_overlapping_steering_holds_wasted_frames_despite_identical_inputs_and_state() -> None:
    env = start("B", 4, 11)
    sim = CountPrefixes()
    model = actor(Path(os.environ["EXCITEBIKE_ACTOR"]))
    ledger = Ledger()
    ram = env.ram_buffer().copy()
    decide(env, sim, model, random.Random(44), ledger, 0, clean=True)
    assert 0 < sim.calls < 16 * 3 * SIMULATIONS
    assert ledger.visits[0].sum() == SIMULATIONS
    assert (ledger.indices[0] >= 0).all()
    np.testing.assert_array_equal(env.ram_buffer(), ram)


@pytest.mark.parametrize(("mode", "track"), [("A", 1), ("B", 4)])
def test_cached_segments_match_uninterrupted_moves_across_turns_and_horizons(mode: str, track: int) -> None:
    env = start(mode, track, 11)
    race = Race(env)
    reference = Game(rom_path())
    sim = Game(rom_path())
    cache = Transitions()
    for turn in range(4):
        snapshot = env.save_state()
        for steer in range(len(STEERING)):
            action = (2, steer)
            reference.load_state(snapshot)
            ram = reference.ram_buffer()
            pace = Pace(velocity(ram))
            horizon = 1 + turn % 3
            gain, kind = advance(reference, ram, action, horizon, pace)
            expected = ram.copy()
            outcome, rank = resolve(reference, kind)
            end, score, label, clean = cache.advance(sim, snapshot.tobytes(), action, horizon, int(race.ram[0x12]))
            assert (score, label, end.rank, clean) == (gain - 4 * pace.drops, outcome, rank, pace.clean)
            np.testing.assert_array_equal(end.ram, expected)
            assert end.state is not None
            sim.load_state(np.frombuffer(end.state, np.uint8))
            for pad in buttons((1, 0)):
                reference.step_raw(pad)
                sim.step_raw(pad)
                np.testing.assert_array_equal(reference.ram_buffer(), sim.ram_buffer())
        race.play(buttons((2, turn)))


@pytest.mark.parametrize("depth", (2, 3))
def test_native_and_full_snapshot_search_keep_every_visit_value_and_exploration_draw(depth: int) -> None:
    live = start("B", 4, 11)
    race = Race(live)
    model = actor(Path(os.environ["EXCITEBIKE_ACTOR"]), depth)
    native, reference = Game(rom_path()), CountPrefixes()
    a, b = Ledger(depth), Ledger(depth)
    rng_a, rng_b = random.Random(44), random.Random(44)
    for i in range(12):
        reference.prefixes.clear()
        expected = decide(live, reference, model, rng_b, b, i, clean=race.clean)
        assert decide(live, native, model, rng_a, a, i, clean=race.clean) == expected
        assert rng_a.getstate() == rng_b.getstate()
        assert a.size == b.size
        for name in ("trace", "indices", "values", "outcomes", "ranks", "visits", "recommended", "policy"):
            np.testing.assert_array_equal(getattr(a, name)[i], getattr(b, name)[i], err_msg=name)
        race.play(buttons(expected[0]))
    np.testing.assert_array_equal(a.states[: a.size], b.states[: b.size])
    with pytest.raises(ValueError, match="fresh MCTS record"):
        decide(live, native, model, rng_a, a, 0, clean=race.clean)
