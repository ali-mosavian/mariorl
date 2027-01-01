from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.evaluate import report
from mario_rl.game import LEVELS
from mario_rl.game import advance
from mario_rl.game import idle
from mario_rl.game import start
from mario_rl.learning import batches
from mario_rl.learning import search_loss
from mario_rl.policy import ACTIONS
from mario_rl.policy import ONE_HOT
from mario_rl.policy import PAD
from mario_rl.policy import Policy
from mario_rl.policy import observe
from mario_rl.policy import previous
from mario_rl.replay import Branches
from mario_rl.replay import histories
from mario_rl.rewards import DEATH
from mario_rl.rewards import DISCOUNT
from mario_rl.rewards import FINISH
from mario_rl.rewards import episode_return
from mario_rl.rewards import returns
from mario_rl.runtime import Run
from mario_rl.search import SIMULATIONS
from mario_rl.search import WIDTH
from mario_rl.search import explore
from mario_rl.search import plan_chunk
from mario_rl.trajectories import Result
from mario_rl.trajectories import Snapshot
from mario_rl.trajectories import Trace
from mario_rl.trajectories import rollout

rom = pytest.mark.skipif(not os.environ.get("MARIO_ROM"), reason="MARIO_ROM not set")


@pytest.mark.parametrize("win", [False, True])
def test_a_half_level_death_never_pays_more_than_the_flag(win: bool) -> None:
    x = np.arange(40, 40 + 560 * 4, 4)
    result = returns(x, win)
    tail = 0.0
    for i in reversed(range(len(x))):
        phi = (x[i] - 40) * 0.05
        if i == len(x) - 1:
            tail = (FINISH if win else DEATH) - phi
        else:
            tail = DISCOUNT * ((x[i + 1] - 40) * 0.05 + tail) + (1 - DISCOUNT) * DEATH - phi
        assert result[i] == np.float32(tail)
    assert result[0] == pytest.approx(episode_return(40, len(x), win, not win))
    assert returns(x[:280], False)[0] < returns(x, True)[0]
    assert episode_return(40, len(x), False, False) is None


def test_a_duplicate_start_cannot_cover_a_missing_start() -> None:
    rows = [dict(level=lv, delay=d, clear=True) for lv in LEVELS for d in (0, 1)]
    assert report(rows, (0, 1))["perfect_levels"] == 32
    rows[1] = rows[0]
    with pytest.raises(ValueError):
        report(rows, (0, 1))


def test_balancing_visits_every_example_once_even_when_wins_are_rare() -> None:
    groups = list(torch.tensor_split(torch.arange(102), [1, 6, 70]))
    selected = list(batches(groups, 16))
    assert len(selected) == 7
    assert torch.equal(torch.cat(selected).sort().values, torch.arange(102))


@rom
def test_rollouts_explore_after_expansion_and_preserve_a_greedy_baseline(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    env = start((1, 1))
    first = Snapshot.take(env, b"", (1, 1))
    tree = Trace(tmp_path / "trial.npz", (1, 1), 0)
    torch.manual_seed(28)
    policy = Policy(width=32)
    plan_chunk(env, tree, first, 314, 0, policy)
    counts = tree.exploration
    assert tree.parents.count(-1) == WIDTH
    assert counts["rollout_random"] > 0 and counts["rollout_policy"] > 0
    assert counts["mixed_paths"] + counts["pure_policy_paths"] == SIMULATIONS
    assert counts["pure_policy_paths"] > 0 and counts["varied_first_button"] == 1


@rom
def test_cached_rollouts_and_short_deaths_use_the_actual_buttons_and_parent_ram(tmp_path: Path) -> None:
    level = (1, 4)
    tree = Trace(tmp_path / "tree.npz", level, 0)
    assert explore(level, tree)
    env = start(level)
    root = Snapshot.take(env, b"", level)
    edge = tree.edge(tree.root(root), root)
    for _ in range(10):
        assert not tree.step(env, env.ram_buffer(), 0)
    for _ in range(2):
        tree.finish(edge, root, Snapshot.take(env, bytes(10), level), 0.0)
    tree.save()
    assert set(tree.outcomes) == set(Result)
    with np.load(tree.path) as data:
        raw = np.bitwise_xor.accumulate(data["delta"], axis=0)
        past = histories(data["offset"], data["past"], data["actions"])
        offset = data["offset"]
        parent = data["parent"]
        for label in Result:
            i = tree.outcomes.index(label)
            state, actions = rollout(data, i)
            env.load_state(state)
            cursor = tree.leaves[i]
            edges = []
            while cursor >= 0:
                edges.append(cursor)
                cursor = parent[cursor]
            used = 0
            expected = data["past"][edges[-1]]
            for node in reversed(edges):
                for j in range(offset[node], offset[node + 1]):
                    np.testing.assert_array_equal(raw[j], env.ram_buffer())
                    assert past[j] == expected
                    expected = actions[used]
                    used += 1
                    advance(env, actions[used - 1])
            assert used == len(actions)
            assert Snapshot.take(env, actions, level).won == (label == Result.WIN)
    run = Run(tmp_path, 1)
    try:
        branches = Branches.load(run, [tree.path], "cpu")
    finally:
        run.close()
    assert len(branches.ix) == sum(tree.spans)
    assert branches.counts["rollouts"]["stall"] >= 2
    for label in Result:
        assert float(branches.weight[branches.outcome == label].double().sum() / len(branches.ix)) == pytest.approx(
            0.25
        )

    net = Policy(width=32)
    head = torch.nn.Linear(net.width, ACTIONS * len(Result))
    for label in Result:
        ids = torch.where((branches.outcome == label) & branches.near)[0][:128]
        ce, q = search_loss(net, head, branches, ids, torch.as_tensor(ONE_HOT))
        assert torch.isfinite(ce)
        assert bool(q > 0) == (label in (Result.WIN, Result.DEATH))
        net.zero_grad()
        ce.backward()
        assert net.backbone.fc1.weight.grad.abs().sum() > 0


@rom
def test_idle_is_not_padding_and_jump_release_survives_identical_screen_frames() -> None:
    env = start((1, 1))
    ram = env.ram_buffer().copy()
    past = np.array([previous(s) for s in (b"", bytes([0]), bytes([4]), bytes([3]))], dtype=np.uint8)
    assert past[0] == PAD
    assert not np.array_equal(ONE_HOT[past[2]], ONE_HOT[past[3]])
    before = observe(np.stack([ram] * 4), past)
    ram[0x7F9] ^= 1
    after = observe(np.stack([ram] * 4), past)
    assert (before != after).any(axis=1).tolist() == [False, True, True, True]


@rom
@pytest.mark.parametrize(("level", "delays"), [((1, 2), (103, 146, 295, 300)), ((5, 2), (70, 128))])
def test_distant_object_motion_could_turn_a_safe_wait_into_a_fatal_opening_jump(
    level: tuple[int, int], delays: tuple[int, ...]
) -> None:
    frames = []
    for delay in delays:
        env = start(level)
        assert idle(env, delay)
        frames.append(env.ram_buffer().copy())
    past = np.full(len(frames), PAD, np.uint8)
    inputs = observe(np.stack(frames), past)
    assert np.unique(inputs, axis=0).shape[0] == 1
    if level == (1, 2):
        env = start(level)
        falling = env.ram_buffer().copy()
        assert idle(env, 312)
        close = env.ram_buffer().copy()
        neighbours = observe(np.stack([falling, close]), past[:2])
        assert all(not np.array_equal(inputs[0], other) for other in neighbours)


@rom
@pytest.mark.parametrize(
    ("level", "delay", "frame"),
    [
        pytest.param((8, 2), 101, 309, id="old-backstep-caused-early-jump"),
        pytest.param((8, 2), 315, 359, id="late-backstep-missed-jump"),
        pytest.param((5, 1), 257, 357, id="missed-jump-after-15-idle-steps"),
        pytest.param((3, 2), 283, 383, id="missed-jump-after-15-idle-steps-3-2"),
        pytest.param((8, 1), 309, 409, id="missed-jump-after-15-idle-steps-8-1"),
    ],
)
def test_old_buttons_changed_jump_timing_with_identical_ram(level: tuple[int, int], delay: int, frame: int) -> None:
    inputs = []
    for offset in (delay % 4, delay):
        env = start(level)
        assert idle(env, offset)
        buttons = bytes([6]) * 10 + bytes((frame - offset) // 4 - 10)
        for a in buttons:
            assert not advance(env, a)
        inputs.append((env.ram_buffer().copy(), previous(buttons)))
    (state, keys), (delayed, later) = inputs
    np.testing.assert_array_equal(state, delayed)
    assert keys == later
