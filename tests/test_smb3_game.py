"""Game transitions exercised with controller input from power-on."""

import os
from pathlib import Path

import numpy as np
import pytest

from smb3.game import RUN
from smb3.game import Console
from smb3.game import Signal
from smb3.game import position
from smb3.overworld import Course
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.overworld import finish

pytestmark = pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")


def test_map_turn_ignored_on_arrival_cannot_leave_the_player_at_a_crossroads() -> None:
    game = Console()
    prefix = boot(game)
    course, path = enter(game)
    assert course.name == "1-1"
    rendered = Console(render=True)
    rendered.replay(prefix + path)
    np.testing.assert_array_equal(rendered.save(), game.save())
    start, _ = position(game.ram)
    game.hold(RUN, 40)
    assert position(game.ram)[0] > start


def test_return_to_map_after_a_collision_is_never_a_clear() -> None:
    game = Console()
    boot(game)
    course, _ = enter(game)
    assert not finish(game, course)[0]
    game.hold(RUN, 500)
    assert game.signal() == Signal.DEATH
    assert not finish(game, course)[0]
    game.replay(bytes(500))
    assert game.ram[0x736] == 3
    assert not finish(game, course)[0]


def test_third_card_bonus_does_not_add_596_uncontrollable_frames_to_play() -> None:
    # Real controller log through three successive cards, including the five-life bonus.
    buttons = (Path(__file__).with_name("smb3-cards.txt")).read_text().splitlines()
    game = Console(render=True)
    seen = 0
    active = False
    for row in buttons:
        pad, frames = map(int, row.split())
        for _ in range(frames):
            game.step(pad)
            card = game.cartridge()[0x1974] == 0x81
            if card and not active:
                seen += 1
                assert game.signal() == Signal.EXIT
                if seen == 3:
                    won, extra = finish(game, Course(1, (10, 2), 5))
                    assert won and len(extra) > 596
                    return
            active = card
    pytest.fail("Missing third card")
