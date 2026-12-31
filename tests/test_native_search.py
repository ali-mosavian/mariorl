"""A Python frame loop in one teacher silently bypassed the native search path."""

import os
import random
from typing import Never

import numpy as np
import pytest
from mario_single_env import MarioSingleEnv

from excitebike import game as bike
from excitebike.search import search


def python_frame(*args: object) -> Never:
    pytest.fail("A search branch stepped the emulator through Python")


@pytest.mark.skipif(not os.environ.get("EXCITEBIKE_ROM"), reason="EXCITEBIKE_ROM not set")
def test_teacher_search_stays_native_and_restores_the_live_race(monkeypatch: pytest.MonkeyPatch) -> None:
    env = bike.start("A", 1)
    root = env.save_state()
    monkeypatch.setattr(MarioSingleEnv, "step_raw", python_frame)
    action, branches = search(env, random.Random(42))
    assert action == (2, 0)
    assert len(branches) == 16
    assert [b.path[0][1] for b in branches[:9]] == list(range(9))
    assert sum(len(b.path) for b in branches) == 80
    np.testing.assert_array_equal(env.save_state(), root)


@pytest.mark.skipif(not os.environ.get("EXCITEBIKE_ROM"), reason="EXCITEBIKE_ROM not set")
def test_an_interrupted_expansion_must_not_advance_the_live_rider() -> None:
    env = bike.start("A", 1)
    root = env.save_state()

    class Interrupted(random.Random):
        def choice(self, options: list[int]) -> Never:
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        search(env, Interrupted(42), 48)
    np.testing.assert_array_equal(env.save_state(), root)
