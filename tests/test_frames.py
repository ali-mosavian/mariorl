import os
from time import monotonic_ns

import mario_single_env as native
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")


def test_render_and_rewind_still_cost_real_frames():
    env = native.MarioSingleEnv(os.environ["MARIO_ROM"])
    env.reset(1, 1)
    counter = np.zeros(4, dtype=np.uint64)
    counter[2] = 6
    native.measure(counter)
    try:
        state = env.save_state()
        original = env.ram_buffer().copy()
        for _ in range(5):
            env.step_raw(130)
        assert not np.array_equal(env.ram_buffer(), original)
        env.load_state(state)
        np.testing.assert_array_equal(env.ram_buffer(), original)
        assert counter.tolist() == [5, 0, 6, 0]
        before = monotonic_ns()
        env.step_raw_render(0)
        after = monotonic_ns()
        for _ in range(3):
            env.step_raw(0)
        assert counter[:3].tolist() == [9, 1, 6]
        assert before <= int(counter[3]) <= after
    finally:
        native.measure(np.zeros(4, dtype=np.uint64))


def test_video_and_headless_keep_same_game_state():
    env = native.MarioSingleEnv(os.environ["MARIO_ROM"])
    env.reset(1, 1)
    origin = env.save_state()
    keys = [130] * 52 + [131] * 18 + [0] * 3 + [129] * 64
    for key in keys:
        env.step_raw(key)
    expected = env.ram_buffer().copy()
    env.load_state(origin)
    for key in keys:
        env.step_raw_render(key)
    np.testing.assert_array_equal(expected, env.ram_buffer())
