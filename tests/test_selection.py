from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from mario_rl.game import LEVELS
from mario_rl.game import advance
from mario_rl.game import idle
from mario_rl.game import start
from mario_rl.policy import Policy
from mario_rl.search import CHUNK
from mario_rl.search import plan_chunk
from mario_rl.trajectories import Snapshot
from mario_rl.trajectories import Trace

pytestmark = pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")


class TimedJump:
    @staticmethod
    def action(ram: np.ndarray, actions: bytes) -> int:
        return 0 if len(actions) < 149 else 2


def test_a_jump_on_the_last_step_of_the_preview_did_not_cancel_the_opening_wait(tmp_path: Path) -> None:
    level = (4, 3)
    delay = 4
    env = start(level)
    turn = 12
    prefix = bytes(turn * CHUNK)
    assert idle(env, delay + 4 * len(prefix))
    anchor = Snapshot.take(env, prefix, level)
    tree = Trace(tmp_path / "wait.npz", level, delay)
    seed = 314 + LEVELS.index(level) + 32 * delay
    chosen = plan_chunk(env, tree, anchor, seed, turn, TimedJump(), turn)
    assert chosen is not None
    assert chosen.actions == prefix + bytes(CHUNK)
    assert tree.exploration["mixed_paths"] > 0


@pytest.mark.skipif(not os.environ.get("MARIO_RUN"), reason="requires a freshly trained policy")
@pytest.mark.parametrize("use_value", [False, True])
@pytest.mark.parametrize(
    ("level", "delay", "turn", "stalled"),
    [
        pytest.param((8, 4), 30, 36, 0, id="automatic-pipe-reset-x"),
        pytest.param((8, 1), 0, 0, 0, id="opening-run-up"),
        pytest.param((3, 2), 30, 0, 0, id="late-backstep"),
        pytest.param((3, 3), 4, 14, 14, id="backstep-after-wait"),
        pytest.param((3, 3), 12, 14, 14, id="delayed-backstep-after-wait"),
    ],
)
def test_search_replaced_a_safe_pipe_or_backstep_with_a_losing_sprint(
    tmp_path: Path, level: tuple[int, int], delay: int, turn: int, stalled: int, use_value: bool
) -> None:
    net = Policy.load(Path(os.environ["MARIO_RUN"]) / "pretrained.pt")
    env = start(level)
    assert idle(env, delay)
    controls = b""
    for _ in range(turn * CHUNK):
        a = net.action(env.ram_buffer(), controls)
        assert not advance(env, a)
        controls += bytes([a])
    anchor = Snapshot.take(env, controls, level)
    trace = Trace(tmp_path / "pipe.npz", level, delay)
    chosen = plan_chunk(
        env, trace, anchor, 314 + LEVELS.index(level) + 32 * delay, turn, net, stalled, use_value=use_value
    )
    env.load_state(anchor.state)
    while len(controls) < (turn + 1) * CHUNK:
        a = net.action(env.ram_buffer(), controls)
        assert not advance(env, a)
        controls += bytes([a])
    assert chosen is not None
    assert chosen.actions == controls


@pytest.mark.skipif(not os.environ.get("MARIO_RUN"), reason="requires a freshly trained policy")
def test_branch_updates_erased_all_128_pretrained_clears_before_the_next_imitation_epoch() -> None:
    points = json.loads((Path(os.environ["MARIO_RUN"]) / "rewards.json").read_text())
    before = [p for p in points if p["phase"] == "Pretraining"][-1]
    after = next(p for p in points if p["phase"] == "Self-play")
    assert before["clears"] == after["clears"] == before["starts"] == 128
