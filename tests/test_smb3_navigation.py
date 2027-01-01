"""An unreachable right wall used to outscore entering a pipe or taking a door."""

import os
import random
from dataclasses import replace

import numpy as np
import pytest

from smb3.atlas import starts
from smb3.game import BUTTONS
from smb3.game import DOWN
from smb3.game import UP
from smb3.game import A
from smb3.game import Console
from smb3.moves import CHUNK
from smb3.moves import WIDTH
from smb3.observation import Scene
from smb3.search import plan
from smb3.search import progress
from smb3.traces import Trace

pytestmark = pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")


@pytest.mark.parametrize(
    ("world", "name", "x", "y", "pad"),
    [(1, "1-5", 2248, 272, UP), (3, "3-2", 1976, 272, DOWN), (7, "7-6", 320, 336, UP)],
)
def test_a_room_exit_behind_mario_beats_charging_the_right_wall(
    world: int, name: str, x: int, y: int, pad: int
) -> None:
    from smb3.navigation import Navigator

    game = Console()
    game.load(next(s.state for s in starts((world,)) if s.course.name == name))
    near = replace(Scene.read(game), x=x + 32, y=y, scroll=max(0, x - 160))
    entrance = replace(near, x=x)
    wall = replace(near, x=x + 8)
    focus = Navigator().focus(game, near)
    assert focus.goal is not None
    assert (focus.goal.x, focus.goal.y, focus.goal.pad) == (x, y, pad)
    assert focus.score(near, entrance, progress(near, entrance)) > focus.score(near, wall, progress(near, wall))
    options = focus.proposals(entrance, 0, random.Random(7))
    assert len(set(options)) == WIDTH
    assert all(len(move) == CHUNK and set(move) <= set(BUTTONS) for move in options)
    assert bytes([pad] * CHUNK) in options
    if focus.goal.overhead:
        assert any(A in move and UP in move for move in options)


def test_using_two_segments_of_a_safe_rollout_preserves_the_complete_emulator_state() -> None:
    from smb3.navigation import Navigator

    game = Console()
    start = starts((1,))[0]
    game.load(start.state)
    focus = Navigator().focus(game, Scene.read(game))
    choice = plan(game, start.course, 0, random.Random(42), Trace(), focus=focus)
    assert choice.safe and len(choice.pads) == CHUNK * 4 * 2
    game.load(start.state)
    game.replay(choice.pads)
    np.testing.assert_array_equal(game.save(), choice.snapshot)


def test_moving_against_a_tall_wall_outscored_moving_up_to_its_only_opening() -> None:
    from smb3.navigation import Navigator

    game = Console()
    game.load(next(s.state for s in starts((8,)) if s.course.name == "8-hand-3"))
    blocked = replace(Scene.read(game), x=493, y=320, scroll=384)
    wall = replace(blocked, x=499, y=320)
    above = replace(blocked, x=400, y=240)
    focus = Navigator().focus(game, blocked)
    assert focus.score(blocked, above, progress(blocked, above)) > focus.score(blocked, wall, progress(blocked, wall))
