from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mario_rl.evaluate import play
from mario_rl.game import start
from mario_rl.policy import PAD
from mario_rl.recovery import load_plan
from mario_rl.recovery import summary


def test_all_320_frozen_mistakes_use_the_same_ten_delays_every_level() -> None:
    plans = load_plan(Path(__file__).with_name("mistakes.csv"))
    assert len(plans) == 32
    assert all(tuple(p) == (17, 20, 23, 26, 29, 34, 41, 48, 57, 63) for p in plans.values())


@pytest.mark.skipif(not os.environ.get("MARIO_RUN"), reason="requires training data")
def test_recovery_starts_were_never_used_for_imitation_or_self_play() -> None:
    plans = load_plan(Path(__file__).with_name("mistakes.csv"))
    run = Path(os.environ["MARIO_RUN"])
    for group in ("practice", "openings", "selfplay"):
        for path in (run / group).glob("*.npz"):
            world, level, delay = map(int, path.stem.split("-"))
            assert delay not in plans[world, level], path


@pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")
def test_use_the_forced_button_as_history_and_exclude_missed_or_unchanged_inputs() -> None:
    class Runner:
        def choose(self, ram: np.ndarray, past: np.ndarray) -> np.ndarray:
            if self.step == 0:
                assert np.all(past == PAD)
            elif self.step == 1:
                np.testing.assert_array_equal(past, [3, 4, 3])
            else:
                assert np.all(past == 3)
            self.step += 1
            return np.full(len(past), 3, np.uint8)

        step = 0

    lv = (1, 1)
    rows = play(Runner(), [start(lv) for _ in range(3)], lv, (0, 1, 2), True, mistakes=((100, 0), (0, 4), (1, 3)))
    assert rows[0]["intended"] is None
    assert rows[1]["actions"].startswith("43")
    assert rows[1]["intended"] == rows[2]["intended"] == 3
    assert rows[2]["actions"][1] == "3"
    assert summary(rows) == dict(scheduled=3, unreached=1, unchanged=1, mistakes=1, recovered=0)
