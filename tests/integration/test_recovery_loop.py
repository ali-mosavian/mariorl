"""Replay checks for counterfactual MCTS training data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import start
from mario_rl.mcts.recovery import search
from mario_rl.mcts.recovery import snapshot
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import roll
from mario_rl.models.level_policy import network
from mario_rl.training.interventions import Trial
from mario_rl.training.recovery_data import replay
from mario_rl.training.recovery_data import targets
from mario_rl.training.recovery_data import verify_tree
from mario_rl.training.recovery_play import play

pytest.importorskip("mario_single_env")
FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.mark.parametrize("stage", ["plan", "verify"])
def test_other_nes_filters_changed_the_live_3_2_snapshot_and_broke_second_root_replay(stage: str) -> None:
    level = (3, 2)
    prefix = decode("6666666666000001")
    policy = network(32, "cpu").eval()
    for parameter in policy.parameters():
        torch.nn.init.zeros_(parameter)
    live = start(level)
    assert idle(live, 31)
    for act in prefix:
        assert not advance(live, act)
    before = snapshot(live)
    tree = search(policy, live, level, prefix, simulations=16, budget=60, seed=3)
    if stage == "verify":
        clone = start(level)
        clone.load_state(before)
        chosen = decode(tree["branches"][tree["chosen"]]["actions"])
        verify_tree(live, clone, level, tree, prefix + chosen)
    np.testing.assert_array_equal(snapshot(live), before)


def test_cutoff_produces_eight_unknown_values_and_no_imitation_on_a_losing_route() -> None:
    trial = Trial((1, 1), 2, 8, 2, True)
    policy = network(32, "cpu").eval()
    game = play(policy, trial, 3, 16, cap=20)
    assert game["changed"] and game["outcome"] == End.LIMIT
    (tree,) = game["trees"]
    assert sum(tree["visits"]) == len(tree["branches"]) == 16
    assert [b["actions"][0] for b in tree["branches"][:8]] == list("01234567")
    data = replay(game, start(trial.level), start(trial.level))
    assert data["target"].tolist() == [-1]
    assert data["previous"][0, -1] == game["forced"]
    assert data["value"].tolist() == data["risk"].tolist() == [[-1] * 8]
    tree["branches"][2]["ram"] = "bad"
    with pytest.raises(ValueError, match="branch replay diverged"):
        replay(game, start(trial.level), start(trial.level))


def test_winning_suffix_excludes_the_forced_control_that_knocked_mario_off_course() -> None:
    env = power_on()
    enter_level(env, (1, 1))
    actions = decode((FIXTURES / "power-1-1.txt").read_text().strip())
    row = roll(None, (1, 1), [env], len(actions), overrides=[actions])[0]
    assert row["outcome"] == End.WIN

    env = power_on()
    enter_level(env, (1, 1))
    row.update(
        level=(1, 1),
        delay=0,
        requested=9,
        forced=actions[9],
        intended=0,
        changed=True,
        clear=True,
        controls_sha256=hashlib.sha256(bytes(BUTTONS[a] for a in actions)).hexdigest(),
    )
    data = replay(row, env)
    assert data["target"].tolist() == list(actions[10:])
    assert data["previous"][0, -1] == actions[9]


def test_5_4_axe_followed_by_death_never_becomes_a_clear_in_counterfactual_rollouts() -> None:
    fixture = json.loads((FIXTURES / "axe-5-4.json").read_text())
    actions = bytes(fixture["actions"])
    live = start((5, 4))
    assert idle(live, fixture["delay"])
    for a in actions[:-1]:
        assert not advance(live, a)
    branch = roll(None, (5, 4), [live], 1, overrides=[actions[-1:]])[0]
    assert branch["ending_frames"] == 2
    assert targets(branch) == (0, 1)


def test_matching_position_alone_still_died_after_one_four_frame_movement_during_the_1_1_wait() -> None:
    plan = decode((FIXTURES / "forecast-1-1.txt").read_text().strip())
    clean = start((1, 1))
    assert idle(clean, 6, True)
    assert roll(None, (1, 1), [clean], len(plan), overrides=[plan], render=True)[0]["outcome"] == End.WIN
    policy = network(32, "cpu").eval()
    for parameter in policy.parameters():
        torch.nn.init.zeros_(parameter)
    trial = Trial((1, 1), 6, 74, 1, True)
    game = play(policy, trial, 277187296447733321, 16, roots=1, forecast=plan)
    assert game["changed"] and game["actions"][74] == "1"
    assert game["clear"]
    (tree,) = game["trees"]
    assert sum(tree["visits"]) == len(tree["branches"]) == 16
    assert tree["chosen"] >= 8
    assert tree["branches"][tree["chosen"]]["proposal"] == "adjusted"
    live = start(trial.level)
    prefix = decode(game["actions"][:75])
    assert idle(live, trial.delay, True)
    assert roll(None, trial.level, [live], len(prefix), overrides=[prefix], render=True)[0]["outcome"] == End.LIMIT
    fast = search(
        policy,
        live,
        trial.level,
        prefix,
        simulations=16,
        budget=tree["budget"],
        seed=tree["seed"],
        forecast=(plan, trial.delay),
        stop_on_win=True,
    )
    assert sum(fast["visits"]) == len(fast["branches"]) == tree["chosen"] + 1 < 16
    assert fast["branches"] == tree["branches"][: len(fast["branches"])]
    assert fast["chosen"] == tree["chosen"]
    data = replay(game, start(trial.level), start(trial.level))
    assert data["value"].shape == (1, 8)
    assert data["target"].tolist() == list(decode(game["actions"])[75:])


def test_a_missed_midair_button_killed_1_1_even_after_the_first_motion_repair() -> None:
    plan = decode((FIXTURES / "tracking-1-1.txt").read_text().strip())
    level = (1, 1)
    env = start(level)
    assert idle(env, 219, True)
    at = 138
    assert roll(None, level, [env], at, overrides=[plan[:at]], render=True)[0]["outcome"] == End.LIMIT
    origin = snapshot(env)
    prefix = plan[:at] + bytes([1])
    assert plan[at] == 5 and not advance(env, 1)
    state = snapshot(env)
    policy = network(32, "cpu").eval()
    for parameter in policy.parameters():
        torch.nn.init.zeros_(parameter)
    tree = search(
        policy,
        env,
        level,
        prefix,
        seed=478,
        simulations=14,
        budget=350,
        stall=0,
        forecast=(plan, origin),
        stop_on_win=True,
    )
    branches = tree["branches"]
    assert branches[8]["outcome"] == branches[9]["outcome"] == End.DEATH
    chosen = branches[tree["chosen"]]
    assert chosen["outcome"] == End.WIN
    assert chosen["proposal"] == "tracking" and 0 < chosen["motion_probes"] <= 3600
    assert np.array_equal(snapshot(env), state)
    edge = decode(chosen["actions"])
    actual = roll(None, level, [env], len(edge), overrides=[edge], render=True)[0]
    assert actual["ram"] == chosen["ram"] and actual["outcome"] == End.WIN
