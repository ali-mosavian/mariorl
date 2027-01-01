"""An episode count or an after-the-fact meter overshoots a physical-frame limit."""

import os
import random

import mario_single_env as native
import numpy as np
import pytest

from smb3.game import Console
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.search import plan
from smb3.traces import Trace

pytestmark = pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")


def test_rewind_and_rendered_replay_cannot_refund_or_overrun_the_last_frame() -> None:
    game = Console()
    replay = Console(render=True)
    state = game.save()
    budget = native.FrameBudget(3)

    def simulate() -> None:
        game.replay(bytes(2))
        game.restore(state)
        replay.step(0)
        game.step(8)

    with pytest.raises(native.FrameLimit):
        budget.run(simulate)
    assert (budget.used, budget.rendered) == (3, 1)
    np.testing.assert_array_equal(game.save(), state)
    game.step(0)
    np.testing.assert_array_equal(game.save(), replay.save())


def test_stop_inside_native_search_matches_physical_meter_and_does_not_leak() -> None:
    game = Console()
    boot(game)
    course, _ = enter(game)
    trace = Trace()
    counter = np.zeros(4, np.uint64)
    native.measure(counter)
    try:
        budget = native.FrameBudget(333)
        with pytest.raises(native.FrameLimit):
            budget.run(lambda: plan(game, course, 0, random.Random(42), trace))
        assert trace.visits
        assert budget.used == int(counter[0]) == 333
        assert budget.rendered == int(counter[1]) == 0
        with pytest.raises(ZeroDivisionError):
            native.FrameBudget(1).run(lambda: 1 / 0)
        game.replay(bytes(2))
        assert counter[0] == 335
    finally:
        native.measure(np.zeros(4, np.uint64))


def test_expired_collection_window_cannot_start_an_extra_emulator_frame() -> None:
    game = Console()
    original = game.save()
    budget = native.FrameBudget.timed(0.0)
    with pytest.raises(native.FrameLimit):
        budget.run(lambda: game.step(8))
    assert budget.used == 0
    np.testing.assert_array_equal(game.save(), original)
