"""An early loss blocked later worlds. Offscreen panels and map ambushes were lost."""

import os
from collections import Counter

import pytest

from smb3.game import ENCOUNTER
from smb3.game import Console
from smb3.overworld import NUMBERED
from smb3.overworld import in_control
from smb3.overworld import panel

pytestmark = pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")


def test_world_eight_castle_four_screens_in_was_out_of_bounds() -> None:
    from smb3.atlas import world_map

    game = Console()
    world_map(game, 8)
    bank = game.cartridge()
    assert panel(bank, (60, 7)) == 0xCC
    assert panel(bank, (64, 7)) == -1


def test_a_failed_opening_cannot_exclude_later_worlds_or_repeat_a_room_as_a_new_numbered_stage() -> None:
    from smb3.atlas import starts

    catalog = starts()
    assert Counter(s.course.world for s in catalog) == dict(enumerate((9, 12, 14, 12, 16, 17, 14, 11), 1))
    assert len({s.course.name for s in catalog}) == len(catalog)
    numbered = set()
    game = Console()
    for start in catalog:
        game.load(start.state)
        course = start.course
        assert game.world == course.world and in_control(game.ram) and not game.signal()
        assert (game.ram[0x729] == ENCOUNTER) == (course.encounter is not None)
        bank = game.cartridge()
        x, y = course.cell
        assert bank[0x1976:0x197C:2] == bytes((y * 16, x // 16, x % 16 * 16))
        if course.tile in NUMBERED and course.encounter is None:
            numbered.add(bank[0x1EB9:0x1EBD])
    assert len(numbered) == 56


def test_panning_preserves_opponents_and_identical_rendered_starts() -> None:
    from smb3.atlas import starts

    fast = starts((2,))
    rendered = starts((2,), render=True)
    assert [s.digest for s in fast] == [s.digest for s in rendered]
    assert sum(s.course.encounter is not None for s in fast) == 3
    assert sum(s.course.tile == 0x69 for s in fast) == 1


def test_long_encounter_sent_search_after_a_piranha_instead_of_crossing_the_stage() -> None:
    from smb3.atlas import starts
    from smb3.observation import Scene

    game = Console()
    for start in starts((1, 7)):
        if start.course.encounter is None:
            continue
        game.load(start.state)
        scene = Scene.read(game)
        assert bool(scene.target) == (scene.width == 256)


def test_final_rescue_does_not_wait_for_a_map_that_never_returns() -> None:
    from smb3.atlas import starts
    from smb3.overworld import finish

    game = Console()
    castle = next(s for s in starts((8,)) if s.course.tile == 0xCC)
    game.load(castle.state)
    r = game.ram
    r[0x78D] = 1
    assert not finish(game, castle.course)[0]
    r[0x14] = 1
    assert finish(game, castle.course)[0]
    game.load(castle.state)
    r[0x78D] = r[0x14] = r[0x713] = 1
    assert not finish(game, castle.course)[0]
