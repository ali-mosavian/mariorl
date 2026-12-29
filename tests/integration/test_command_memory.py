"""Reproduce the observed 1-1 failure with the actual NES, with and without feedback."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.mcts.recovery import snapshot
from mario_rl.mcts.response import plan_after_change
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import end_state
from mario_rl.mcts.rollout import pad
from mario_rl.mcts.rollout import play_trials
from mario_rl.mcts.rollout import roll
from mario_rl.models.level_policy import network
from mario_rl.models.reaction import MOTION_FIELDS
from mario_rl.models.reaction import Memory
from mario_rl.models.reaction import responses
from mario_rl.training.interventions import Trial
from scripts.evaluate_command_memory import check_feedback

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.mark.parametrize("at", [64, 74, 89])
def test_one_unrequested_step_during_the_1_1_wait_made_the_rest_of_a_winning_jump_sequence_fatal(at: int) -> None:
    plan = decode((FIXTURES / "forecast-1-1.txt").read_text().strip())
    case = json.loads((FIXTURES / "response-1-1.json").read_text())
    memory = Memory(responses(case))
    level = (1, 1)
    env = start(level)
    reference = start(level)
    broken = start(level)
    assert all(idle(e, 6, True) for e in [env, reference, broken])
    received = -1
    hit = False
    for i, command in enumerate(plan):
        before = env.ram_buffer().copy()
        observed = memory.observe(env.ram_buffer(), received)
        assert np.array_equal(before, env.ram_buffer())
        assert np.array_equal(memory.commands, pad(plan[:i]))
        if i > at:
            assert np.array_equal(observed[list(MOTION_FIELDS)], reference.ram_buffer()[list(MOTION_FIELDS)])
        request = memory.issue(command)
        received = 1 if i == at else request
        done = advance(env, received)
        advance(reference, command)
        if not hit:
            hit = advance(broken, 1 if i == at else command)
        if done:
            break
    assert hit and end_state(broken, level, False)[0] == End.DEATH
    assert done and end_state(env, level, False)[0] == End.WIN
    assert memory.mismatches == memory.repairs == 1


def test_only_the_lane_that_received_a_different_button_executes_a_response() -> None:
    data = json.loads((FIXTURES / "response-1-1.json").read_text())
    policy = network(32, "cpu").eval()
    for parameter in policy.parameters():
        torch.nn.init.zeros_(parameter)
    jobs = [Trial((1, 1), 6, 74, b) for b in (0, 1)]
    jobs.append(Trial((1, 1), 6))
    rest, movement, normal = play_trials(policy, jobs, render=True, cap=90, responses=responses(data))
    assert rest["actions"] == normal["actions"] == "0" * 90
    assert not rest["mismatches"] and not normal["mismatches"]
    assert movement["mismatches"] == movement["responses"] == 1
    assert movement["actions"] == "0" * 74 + "1" + data["responses"]["1-1"]["1"]["option"] + "0" * 8
    plain = play_trials(policy, jobs[1:2], render=True, cap=90, responses={})[0]
    assert plain["mismatches"] == 1 and not plain["responses"]
    assert plain["actions"] == "0" * 74 + "1" + "0" * 15


def test_a_mistake_after_launch_cannot_start_an_opening_sequence() -> None:
    data = json.loads((FIXTURES / "response-1-1.json").read_text())
    memory = Memory(responses(data))
    game = start((1, 1))
    assert memory.issue(3) == 3
    memory.observe(game.ram_buffer(), 3)
    assert memory.issue(0) == 0
    memory.observe(game.ram_buffer(), 1)
    assert memory.issue(2) == 2
    assert memory.mismatches == 1 and memory.repairs == 0


def test_a_negative_transient_or_a_mismatched_motion_basis_cannot_reach_the_controller() -> None:
    data = json.loads((FIXTURES / "response-1-1.json").read_text())
    with pytest.raises(ValueError, match="motion"):
        responses({**data, "fields": list(reversed(MOTION_FIELDS))})
    data["responses"]["1-1"]["1"]["transient"] = -1
    with pytest.raises(ValueError, match="Malformed"):
        responses(data)


def test_fresh_results_compared_with_json_replays_rejected_256_matching_starts_as_reordered() -> None:
    policy = network(32, "cpu").eval()
    trial = Trial((1, 1), 6)
    original = play_trials(policy, [trial], render=True, cap=12)
    live = play_trials(policy, [trial], render=True, cap=12, responses={})
    cached = json.loads(json.dumps(original))
    assert check_feedback(live, cached)["attempts"] == 1
    with pytest.raises(ValueError, match="diverged"):
        check_feedback([{**live[0], "ram": ""}], cached)


@pytest.mark.parametrize(("at", "expected"), [(74, 16), (-2, 1)])
def test_search_can_stop_after_a_verified_flag_but_must_count_a_failed_preview_and_forecast(
    at: int, expected: int
) -> None:
    level = (1, 1)
    plan = decode((FIXTURES / "forecast-1-1.txt").read_text().strip())
    policy = network(32, "cpu").eval()
    for parameter in policy.parameters():
        torch.nn.init.zeros_(parameter)
    env = start(level)
    assert idle(env, 6, True)
    past = plan[:at]
    assert roll(None, level, [env], len(past), overrides=[past], render=True)[0]["outcome"] == End.LIMIT
    before = snapshot(env)
    prefix = past + bytes([plan[at] or 1])
    assert not advance(env, prefix[-1])
    current = snapshot(env)
    table = responses(json.loads((FIXTURES / "response-1-1.json").read_text()))
    result = plan_after_change(policy, table, policy, env, level, prefix, before, seed=93, budget=24)
    assert np.array_equal(snapshot(env), current)
    assert result["simulations"] == expected
    if expected == 1:
        assert result["chosen"]["outcome"] == End.WIN and result["tree"] is None
    else:
        assert len(result["tree"]["branches"]) == 14 and result["forecasts"] == 1
        assert result["preview"]["actions"].startswith("6030717")
    actions = decode(result["chosen"]["actions"])
    played = roll(None, level, [env], len(actions), prefix=prefix, overrides=[actions], render=True)[0]
    assert played["ram"] == result["chosen"]["ram"]


def test_a_search_cutoff_was_compared_to_the_final_ram_of_a_longer_greedy_run(tmp_path: Path) -> None:
    from mario_rl.training.recovery_eval import digest
    from scripts.evaluate_response_search import check

    policy = network(32, "cpu").eval()
    for parameter in policy.parameters():
        torch.nn.init.zeros_(parameter)
    weights = tmp_path / "policy.pt"
    torch.save({"width": 32, "model": policy.state_dict()}, weights)
    table = tmp_path / "feedback.json"
    data = json.loads((FIXTURES / "response-1-1.json").read_text())
    data["teacher"] = digest(weights)
    table.write_text(json.dumps(data))
    cfg = {"seed": 291217, "teacher": digest(weights), "actor": digest(weights), "memory": digest(table), "cap": 20}
    trial = Trial((1, 1), 6, 8, 1)
    original = play_trials(policy, [trial], render=True, cap=32)[0]
    expected = play_trials(policy, [trial], render=True, cap=32, responses=responses(data))[0]
    result = check(weights, weights, table, tmp_path, cfg, original, expected)
    assert not result["clear"] and result["simulations"] == 16
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="reproduce"):
        check(weights, weights, table, other, cfg, original, {**expected, "actions": original["actions"]})


@pytest.mark.parametrize("button", [1, 5, 7])
def test_an_option_that_resolved_during_the_wait_reported_negative_frames_after_launch(button: int) -> None:
    from mario_rl.mcts.response_fit import Opening
    from mario_rl.mcts.response_fit import follow
    from mario_rl.mcts.response_fit import offset
    from mario_rl.mcts.response_fit import synchronize

    plan = decode((FIXTURES / "forecast-1-1.txt").read_text().strip())
    case = Opening((1, 1), 6, plan, next(i for i, a in enumerate(plan) if a))
    assert offset(case) == 560
    env = case.before(16)
    state = snapshot(env)
    nominal = plan[case.launch - 16 : case.launch + 36]
    ref = follow(env, state, nominal)
    data = json.loads((FIXTURES / "response-1-1.json").read_text())
    record = data["responses"]["1-1"]["1"]
    found = synchronize(env, state, ref, nominal, button, [record["option"] if button == 1 else ""], 16)
    assert found["transient"] == len(found["player"])
    if button == 1:
        assert found == record
    else:
        assert found["transient"] == 0
