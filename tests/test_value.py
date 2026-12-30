from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.demos import read
from mario_rl.game import advance
from mario_rl.game import position
from mario_rl.game import start
from mario_rl.policy import ONE_HOT
from mario_rl.policy import Policy
from mario_rl.policy import observe
from mario_rl.policy import previous
from mario_rl.rewards import continuation
from mario_rl.search import SIMULATIONS
from mario_rl.search import plan_chunk
from mario_rl.trajectories import Result
from mario_rl.trajectories import Snapshot
from mario_rl.trajectories import Trace
from mario_rl.trajectories import rollout

pytestmark = pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")


@pytest.mark.parametrize("controls", [b"", bytes([0]), bytes([4])])
def test_leaf_value_is_the_mean_over_actions_with_the_right_previous_button(controls: bytes) -> None:
    env = start((1, 1))
    for action in controls:
        assert not advance(env, action)
    ram = env.ram_buffer().copy()
    torch.manual_seed(28)
    net = Policy(width=32)
    past = np.array([previous(controls)], np.uint8)
    scores = net(torch.from_numpy(observe(ram[None], past)), torch.from_numpy(ONE_HOT[past]))
    assert net.value(ram, controls) == pytest.approx(scores.mean().item(), abs=1e-6)


def test_search_used_progress_even_when_the_value_head_disagreed(tmp_path: Path) -> None:
    level = (1, 1)
    env = start(level)
    root = Snapshot.take(env, b"", level)
    torch.manual_seed(28)
    net = Policy(width=32)
    with torch.no_grad():
        net.head.advantage_stream[-1].weight.zero_()
        net.head.advantage_stream[-1].bias[3] = 1
    tree = Trace(tmp_path / "scored.npz", level, 0)
    plan_chunk(env, tree, root, 314, 0, net, use_value=True)
    tree.save()
    assert len(tree.leaves) == SIMULATIONS
    assert Result.DEATH in tree.outcomes and Result.CUTOFF in tree.outcomes
    seen = set()
    with np.load(tree.path) as data:
        for i, edge in enumerate(tree.leaves):
            state, buttons = rollout(data, i)
            env.load_state(state)
            for button in buttons:
                if advance(env, button):
                    break
            if tree.outcomes[i] == Result.DEATH:
                assert tree.scores[i] == -1
                continue
            seen.add(edge)
            value = net.value(env.ram_buffer(), buttons)
            expected = 0.997 ** len(buttons) * (500 * value + 1 + 0.05 * (position(env) - 40)) / 501
            assert tree.scores[i] == pytest.approx(min(0.99, max(-0.99, expected)))
    assert tree.exploration["value_evaluations"] == len(seen)
    assert tree.exploration["value_backups"] == SIMULATIONS - tree.outcomes.count(Result.DEATH)


def test_a_wrapped_castle_position_cannot_turn_a_bad_leaf_into_a_certain_win() -> None:
    assert continuation(-0.2, 0xFFFF, 30) == pytest.approx((0.997**30) * (-100 + 1 - 41 * 0.05) / 501)


def test_non_finite_estimates_cannot_silently_change_the_chosen_move() -> None:
    with pytest.raises(ValueError):
        continuation(float("nan"), 40, 30)


@pytest.mark.parametrize(("sign", "choice"), [(1, 4), (-1, 5)])
def test_changing_only_the_leaf_value_changes_the_recovery_move(tmp_path: Path, sign: int, choice: int) -> None:
    class Runner:
        @staticmethod
        def action(ram: np.ndarray, actions: bytes) -> int:
            return 3

        @staticmethod
        def value(ram: np.ndarray, actions: bytes) -> float:
            return sign * (0.95 if ram[0x1D] else -0.95)

    level = (1, 1)
    env = start(level)
    tree = Trace(tmp_path / "choices.npz", level, 0)
    chosen = plan_chunk(env, tree, Snapshot.take(env, b"", level), 42, 0, Runner(), 2, use_value=True)
    assert chosen is not None
    assert chosen.actions[0] == choice


@pytest.mark.skipif(not os.environ.get("MARIO_RUN"), reason="requires verified demonstrations")
def test_a_confirmed_flag_outranks_every_value_estimate(tmp_path: Path) -> None:
    run = Path(os.environ["MARIO_RUN"])
    policy = Policy.load(run / "pretrained.pt")
    level = (1, 1)
    env = start(level)
    before = read(run / "practice/1-1-000.npz")[:-12]
    for button in before:
        assert not advance(env, button)
    root = Snapshot.take(env, before, level)
    tree = Trace(tmp_path / "goal.npz", level, 0)
    chosen = plan_chunk(env, tree, root, 314, 0, policy, use_value=True)
    assert chosen is not None and chosen.won
    assert Result.WIN in tree.outcomes
    for result, score in zip(tree.outcomes, tree.scores, strict=True):
        assert (score == 1.0) == (result == Result.WIN)
        assert (score == -1.0) == (result == Result.DEATH)
