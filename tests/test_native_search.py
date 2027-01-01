"""A Python frame loop in one teacher silently bypassed the native search path."""

import os
import random
from pathlib import Path
from typing import Never

import mario_single_env as native
import numpy as np
import pytest
from mario_single_env import MarioSingleEnv

from excitebike import game as bike
from excitebike.search import search
from mario_rl import game as mario
from mario_rl.routes import Route
from mario_rl.routes import grow
from mario_rl.search import plan_chunk
from mario_rl.trajectories import Snapshot
from mario_rl.trajectories import Trace
from smb3 import game as smb3
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.search import plan
from smb3.traces import Trace as CourseTrace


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


@pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")
@pytest.mark.parametrize("repair", (False, True))
def test_native_mario_search_retains_rollout_steps_and_visits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repair: bool
) -> None:
    level = (1, 2 if repair else 1)
    env = mario.start(level)
    root = Snapshot.take(env, b"", level)
    trace = Trace(tmp_path / "tree.npz", level, 0)
    monkeypatch.setattr(MarioSingleEnv, "step_raw", python_frame)
    if repair:
        chosen = grow(env, trace, root, Route.ESCAPE, 314, 53, 36)
        assert len(chosen.actions) == 111
        assert (len(trace.leaves), len(trace.actions)) == (53, 912)
    else:
        chosen = plan_chunk(env, trace, root, 314, 0)
        assert chosen is not None and chosen.actions == bytes([5] * 5 + [3] * 4 + [4])
        assert (len(trace.leaves), len(trace.actions)) == (16, 378)
    trace.save()


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_native_mapped_search_keeps_all_simulated_controls_and_stalls(monkeypatch: pytest.MonkeyPatch) -> None:
    game = smb3.Console()
    boot(game)
    course, _ = enter(game)
    trace = CourseTrace()
    monkeypatch.setattr(game, "step", python_frame)
    choice = plan(game, course, 0, random.Random(42), trace)
    assert choice.pads == bytes([smb3.JUMP]) * 24
    data = trace.archive(b"")
    data.validate()
    assert trace.counts == {"STALL": 2, "CUTOFF": 14}
    assert data.steps["frames"].sum() == 936


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
@pytest.mark.parametrize("guided", (False, True))
def test_sibling_proposals_replayed_identical_frames_before_their_first_different_button(guided: bool) -> None:
    class Runner:
        def action(self, state: bytes) -> int:
            return smb3.RUN

        def value(self, state: bytes) -> float:
            return 0.6

    game = smb3.Console()
    boot(game)
    course, _ = enter(game)
    root = game.save()
    rendered = smb3.Console(render=True)
    rendered.restore(root)
    actor = Runner() if guided else None
    expected, actual = CourseTrace(), CourseTrace()
    full = plan(rendered, course, 0, random.Random(42), expected, actor)
    counter = np.zeros(4, np.uint64)
    native.measure(counter)
    try:
        choice = plan(game, course, 0, random.Random(42), actual, actor)
    finally:
        native.measure(np.zeros(4, np.uint64))

    assert choice.pads == full.pads
    np.testing.assert_array_equal(choice.snapshot, full.snapshot)
    np.testing.assert_array_equal(game.save(), rendered.save())
    data = actual.archive(b"")
    assert data.pack() == expected.archive(b"").pack()
    assert actual.counts == expected.counts
    assert 0 < counter[0] < data.steps["frames"].sum()
    assert counter[1] == 0


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
@pytest.mark.parametrize(
    ("change", "shared"), [("none", 48), ("action", 8), ("previous", 0), ("state", 0), ("render", 0)]
)
def test_replanning_repeated_two_segments_but_a_different_input_must_fork(change: str, shared: int) -> None:
    from smb3.observation import observe

    class Guide:
        def __init__(self) -> None:
            self.states: list[bytes] = []

        def action(self, state: bytes) -> int:
            self.states.append(state)
            return smb3.JUMP if change == "action" and len(self.states) == 3 else smb3.RUN

        def value(self, state: bytes) -> float:
            return 0.6

    game = smb3.Console(render=change == "render")
    boot(game)
    course, _ = enter(game)
    first = plan(game, course, 0, random.Random(42), CourseTrace(), Guide(), 1)
    game.restore(first.snapshot)
    previous = smb3.JUMP if change == "previous" else first.pads[-1]
    if change == "state":
        before = observe(game, previous)
        game.ram[0x7F0] ^= 1
        first.snapshot[:] = game.save()
        assert observe(game, previous) == before

    rendered = smb3.Console(render=True)
    rendered.restore(game.save())
    full, actual = CourseTrace(), CourseTrace()
    expected, actor = Guide(), Guide()
    reference = plan(rendered, course, previous, random.Random(43), full, expected, 1)
    counter = np.zeros(4, np.uint64)
    native.measure(counter)
    try:
        choice = plan(game, course, previous, random.Random(43), actual, actor, 1)
    finally:
        native.measure(np.zeros(4, np.uint64))

    assert actor.states == expected.states
    assert choice.pads == reference.pads
    np.testing.assert_array_equal(choice.snapshot, reference.snapshot)
    np.testing.assert_array_equal(game.save(), rendered.save())
    archive = actual.archive(b"")
    assert archive.pack() == full.archive(b"").pack()
    assert actual.counts == full.counts
    assert counter[0] == archive.steps["frames"].sum() - shared
    assert counter[1] == (counter[0] if game.render else 0)
