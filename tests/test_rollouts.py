import os
from pathlib import Path

import numpy as np
import pytest

from mario_rl.game import advance
from mario_rl.game import start
from mario_rl.routes import Route
from mario_rl.routes import grow
from mario_rl.search import SIMULATIONS
from mario_rl.search import plan_chunk
from mario_rl.trajectories import Result
from mario_rl.trajectories import Snapshot
from mario_rl.trajectories import Trace
from mario_rl.trajectories import classify
from mario_rl.trajectories import rollout

pytestmark = pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")


def test_a_saved_tree_replays_every_branch_including_cached_losses(tmp_path: Path) -> None:
    level = (1, 1)
    env = start(level)
    root = Snapshot.take(env, b"", level)
    tree = Trace(tmp_path / "game.npz", level, 0)
    plan_chunk(env, tree, root, 42, 0)
    tree.save()
    with np.load(tree.path) as data:
        assert len(data["result"]) == SIMULATIONS
        for i, expected in enumerate(data["result"]):
            state, actions = rollout(data, i)
            env.load_state(state)
            np.testing.assert_array_equal(env.ram_buffer(), root.ram)
            for k, action in enumerate(actions, 1):
                if advance(env, action):
                    assert k == len(actions)
                    break
            assert classify(root, Snapshot.take(env, actions, level)) == expected


def test_a_successful_backstep_was_labeled_a_stall() -> None:
    level = (8, 1)
    env = start(level)
    before = Snapshot.take(env, b"", level)
    buttons = bytes([6]) * 10
    for a in buttons:
        assert not advance(env, a)
    after = Snapshot.take(env, buttons, level)
    assert before.x - after.x > 8
    assert classify(before, after) == Result.CUTOFF


def test_long_search_dropped_shared_prefixes_from_training_after_revisiting_a_branch(tmp_path: Path) -> None:
    level = (1, 1)
    env = start(level)
    before = bytes([3]) * 5
    for action in before:
        assert not advance(env, action)
    root = Snapshot.take(env, before, level)
    tree = Trace(tmp_path / "long.npz", level, 0)
    grow(env, tree, root, Route.CLOCK, 34, 32, 36)
    tree.save()
    with np.load(tree.path) as data:
        lengths = [len(rollout(data, i)[1]) for i in range(len(data["leaf"]))]
        assert sum(lengths) > len(data["actions"])
        assert np.all(data["past"][data["parent"] < 0] == before[-1])
        np.testing.assert_array_equal(data["span"], lengths)


def test_counting_a_cached_rollout_as_an_expansion_changed_the_last_visit_to_a_death(tmp_path: Path) -> None:
    class Wait:
        @staticmethod
        def action(ram: np.ndarray, actions: bytes) -> int:
            return 0

    level = (4, 4)
    env = start(level)
    root = Snapshot.take(env, b"", level)
    tree = Trace(tmp_path / "suffix.npz", level, 0)
    plan_chunk(env, tree, root, 324, 0, Wait())
    assert len(tree.outcomes) == SIMULATIONS
    assert tree.outcomes[-1] == Result.CUTOFF
    assert tree.leaves.count(tree.leaves[0]) == 3
