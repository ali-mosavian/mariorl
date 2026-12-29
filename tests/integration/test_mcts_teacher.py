"""MCTS must make progress through the actual level geometry."""

from pathlib import Path

import pytest

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from scripts.compare_mcts import snapshot
from scripts.mcts_teacher import search

pytest.importorskip("mario_single_env")


def test_2_2_search_kept_swimming_at_x3010_instead_of_exiting_at_x2872() -> None:
    level = (2, 2)
    env = start(level)
    assert idle(env, 32)
    buttons = (Path(__file__).parents[1] / "fixtures/pipe-2-2.txt").read_text().strip()
    controls = bytes(map(int, buttons))
    for action in controls:
        assert not advance(env, action)
    assert env.x_pos == 3010
    before = snapshot(env, controls)
    best, used = search(env, level, before, seed=4, budget=12, scale=36)
    assert used <= 12
    env.load_state(before.state)
    for action in best.actions[len(controls) :]:
        advance(env, action)
    ram = env.ram_buffer()
    assert (ram[0x74E], ram[0x74F]) == (1, 5)
    assert env.player_state == 8
    assert env.x_pos >= 2872


def test_7_2_search_saved_a_fall_that_died_on_every_next_button() -> None:
    level = (7, 2)
    env = start(level)
    buttons = (Path(__file__).parents[1] / "fixtures/fall-7-2.txt").read_text().strip()
    controls = bytes(map(int, buttons[:-6]))
    for action in controls:
        assert not advance(env, action)
    best, used = search(env, level, snapshot(env, controls), seed=1, budget=1, scale=36)
    assert used == 1
    for action in range(len(BUTTONS)):
        env.load_state(best.state)
        if not advance(env, action):
            return
    pytest.fail(f"No next move survived from x={best.x}")
