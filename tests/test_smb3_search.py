"""Controller proposals and rewards must stay usable when a scrolling room stops."""

import random
from dataclasses import replace

import pytest

from smb3.game import DOWN
from smb3.game import UP
from smb3.moves import propose
from smb3.observation import Scene
from smb3.search import progress

CAMERA = Scene(128, 320, 0, b"room", True, False, True, 2048)


@pytest.mark.parametrize("guided", (False, True))
def test_autoscroll_did_not_offer_up_or_down_so_could_never_enter_a_pipe(guided: bool) -> None:
    options = {pad for i in range(32) for move in propose(CAMERA, 0, random.Random(i), guided=guided) for pad in move}
    assert {UP, DOWN} <= options


def test_stopped_camera_rewarded_waiting_at_screen_center_forever() -> None:
    ahead = replace(CAMERA, x=CAMERA.x + 64)
    assert progress(CAMERA, ahead) > progress(CAMERA, CAMERA)


def test_high_platform_beats_more_horizontal_distance_into_a_pit() -> None:
    start = replace(CAMERA, automatic=False)
    high = replace(start, x=start.x + 120, y=start.y - 64)
    falling = replace(start, x=start.x + 130, y=start.y + 48, grounded=False)
    assert progress(start, high) > progress(start, falling)


def test_every_proposed_input_can_be_trained_including_a_left_jump_without_run() -> None:
    from smb3.game import BUTTONS

    for auto in (False, True):
        for guided in (False, True):
            scene = replace(CAMERA, automatic=auto)
            for seed in range(32):
                options = propose(scene, 0, random.Random(seed), guided=guided)
                for pads in options:
                    assert set(pads) <= set(BUTTONS)


def test_vertical_motion_and_backtracking_were_counted_as_stalling_in_a_fortress() -> None:
    from smb3.search import stationary

    assert not stationary(CAMERA, replace(CAMERA, y=CAMERA.y - 36))
    assert not stationary(CAMERA, replace(CAMERA, x=CAMERA.x - 20))
    assert stationary(CAMERA, CAMERA)


def test_value_head_changes_the_leaf_backup_and_cannot_override_a_real_death() -> None:
    import numpy as np

    from mario_rl.outcomes import Result
    from smb3.search import Node
    from smb3.search import evaluate

    leaf = Node(np.empty(0, dtype=np.uint8), replace(CAMERA, x=150), 0, estimate=-0.75)
    _, bad = evaluate(CAMERA, leaf)
    leaf.estimate = 0.75
    _, good = evaluate(CAMERA, leaf)
    assert good - bad == pytest.approx(0.375)
    leaf.terminal = Result.DEATH
    assert evaluate(CAMERA, leaf) == (Result.DEATH, -1)
