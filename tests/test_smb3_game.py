"""Game transitions exercised with controller input from power-on."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from smb3.game import RUN
from smb3.game import Console
from smb3.game import Signal
from smb3.game import position
from smb3.observation import Scene
from smb3.observation import observe
from smb3.overworld import Course
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.overworld import finish
from smb3.overworld import in_control
from smb3.search import progress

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


def replay_buttons(name: str = "replay", *, full: bool = False) -> bytes:
    # Each token gives a hex pad and a decimal frame count.
    log = Path(__file__).with_name(f"smb3-{name}.txt").read_text()
    log = (log if full else log.partition("\n\n")[0]).split()
    return b"".join(bytes([int(pad, 16)]) * int(n) for pad, n in (token.split("x") for token in log))


def test_tower_exit_to_the_sky_was_scored_as_a_cutoff_on_an_unchanged_panel() -> None:
    from smb3.atlas import starts
    from smb3.overworld import location
    from smb3.overworld import panel

    start = next(level for level in starts((5,)) if level.course.name == "5-tower")
    game = Console(render=True)
    game.load(start.state)
    game.replay(replay_buttons("tower"))
    assert game.signal() == Signal.EXIT
    won, _ = finish(game, start.course)
    assert location(game.ram) == (24, 4)
    assert panel(game.cartridge(), start.course.cell) == start.course.tile
    assert won


def test_split_scroll_diverged_in_rendered_replay_despite_identical_cpu_ram() -> None:
    from smb3.atlas import starts

    start = next(level for level in starts((4,)) if level.course.name == "4-6")
    inputs = replay_buttons("split-scroll")
    search, rendered = Console(), Console(render=True)
    for game in (search, rendered):
        game.load(start.state)
        game.replay(inputs)
    np.testing.assert_array_equal(search.save(), rendered.save())


def readings(game: Console, pads: bytes) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for i, pad in enumerate(pads):
        game.step(pad)
        if i % 17 == 0 and in_control(game.ram):
            digest.update(observe(game, pad))
            count += 1
    return count, digest.hexdigest()


def test_native_observations_match_the_training_encoder_across_bank_switches() -> None:
    game = Console()
    # Digests from the original Python encoder over the recorded power-on game.
    assert readings(game, replay_buttons(full=True)) == (
        685,
        "325c683295284d5df0cd76593e8437c0f5932837c7b6248d4f0344a590d5c18a",
    )
    assert finish(game, Course(1, (8, 10), 8))[0]
    course, _ = enter(game)
    assert readings(game, replay_buttons("encounter")) == (
        57,
        "380af72cf1555a634d2cb6ba77ddcf9663b767424b2509a4777d1455c8867090",
    )
    assert finish(game, course)[0]
    enter(game)
    assert readings(game, replay_buttons("airship")) == (
        148,
        "99345a91d8f951c793be565529f900ce51387a9648c889afedbbb55acd111dbd",
    )


def test_third_card_bonus_does_not_add_596_uncontrollable_frames_to_play() -> None:
    game = Console(render=True)
    seen = 0
    active = False
    for pad in replay_buttons():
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


def test_collecting_the_fortress_orb_cannot_be_rewound_as_a_332_frame_stall() -> None:
    game = Console()
    buttons = replay_buttons()
    game.replay(buttons[:-400])
    assert game.signal() == Signal.PLAY
    game.replay(buttons[-400:-332])
    assert game.signal() == Signal.EXIT
    won, extra = finish(game, Course(1, (6, 6), 0x67))
    assert won and len(extra) > 332


def test_locked_room_rewards_approaching_the_opponent_instead_of_the_right_wall() -> None:
    from dataclasses import replace

    game = Console()
    game.replay(replay_buttons()[:-1332])
    start = Scene.read(game)
    target_x = game.ram[0x95] + 256 * game.ram[0x7A]
    on_target = replace(start, x=target_x, y=start.y - 32)
    right_wall = replace(start, x=start.width - 30)
    assert progress(start, on_target) > progress(start, right_wall)


@pytest.fixture(scope="module")
def boarded() -> np.ndarray:
    game = Console()
    game.replay(replay_buttons(full=True))
    won, _ = finish(game, Course(1, (8, 10), 8))
    assert won
    course, _ = enter(game)
    assert course.name == "1-encounter"
    assert game.ram[0x70A] != 0
    game.replay(replay_buttons("encounter"))
    won, _ = finish(game, course)
    assert won
    course, _ = enter(game)
    assert course.name == "1-airship"
    return game.save()


def test_bridge_and_interception_must_reach_a_playable_airship(boarded: np.ndarray) -> None:
    game = Console()
    game.restore(boarded)
    start, _ = position(game.ram)
    game.hold(RUN, 25)
    assert position(game.ram)[0] > start, "Throne room dialogue or boarding animation counted as play"


def test_wand_pickup_cannot_be_mistaken_for_a_stall_during_the_king_sequence(boarded: np.ndarray) -> None:
    game = Console(render=True)
    game.restore(boarded)
    inputs = replay_buttons("airship")
    game.replay(inputs[:-1])
    assert game.signal() == Signal.PLAY
    game.step(inputs[-1])
    assert game.signal() == Signal.EXIT
    won, _ = finish(game, Course(1, (12, 8), 0xC9))
    assert won and game.world == 2


def test_clock_was_already_cashed_in_by_the_time_exit_was_signalled() -> None:
    from smb3.atlas import starts
    from smb3.rewards import TimeBonus
    from smb3.rewards import timer

    stage = next(s for s in starts((8,)) if s.course.name == "8-castle")
    game = Console(render=True)
    game.load(stage.state)
    bonus = TimeBonus(timer(game.ram), 0.001)
    for pad in replay_buttons("time"):
        game.step(pad)
        bonus.observe(game.ram)
    assert game.signal() == Signal.EXIT and timer(game.ram) == 0
    assert finish(game, stage.course)[0]
    assert bonus.stopped == 230


@pytest.mark.parametrize(("render", "stride"), [(False, 24), (True, 4), (True, 1)])
def test_running_timer_in_a_locked_room_paid_up_to_46_unearned_ticks(render: bool, stride: int) -> None:
    from smb3.atlas import starts
    from smb3.rewards import TimeBonus
    from smb3.rewards import timer

    level = next(s for s in starts((8,)) if s.course.name == "8-encounter-4")
    game = Console(render=render)
    game.load(level.state)
    game.hold(0, 14)
    bonus = TimeBonus(timer(game.ram), 0.001)
    pads = replay_buttons("running-clock")
    for offset in range(0, len(pads), stride):
        game.replay(pads[offset : offset + stride])
        bonus.observe(game.ram)
    assert game.signal() == Signal.EXIT
    assert finish(game, level.course)[0]
    assert bonus.stopped == 164
