"""Confirm online play has no intervention schedule and only calls MCTS when a live mismatch is observed."""

from pathlib import Path
import pytest
import torch

from mario_rl.environment.fceumm import idle, start
from mario_rl.mcts.rollout import decode, pad, roll
from mario_rl.models.level_policy import network
from mario_rl.training.live_recovery import play_live

FIXTURES = Path(__file__).parents[1] / "fixtures"


def scripted(actions: bytes, trigger: bytes | None = None) -> torch.nn.Module:
    policy = network(32, "cpu").eval()
    plan = iter(actions)
    ready = trigger is None
    wanted = torch.from_numpy(pad(trigger or b""))

    def move(obs: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        nonlocal ready
        ready |= len(past) == 1 and torch.equal(past[0], wanted)
        scores = torch.zeros(len(past), 8)
        scores[:, next(plan, 0) if ready else 0] = 1
        return scores

    policy.forward = move
    return policy


@pytest.mark.parametrize("changed", [False, True])
def test_one_live_start_can_recover_the_real_midair_miss_without_a_reference_trajectory(changed: bool) -> None:
    level = (1, 1)
    env = start(level)
    assert idle(env, 219, True)
    at = 138
    route = decode((FIXTURES / "tracking-1-1.txt").read_text().strip())
    requests = []
    teacher = scripted(route[: at + 1] + route[at : at + 1] if changed else route)
    actor = scripted(route[at:], route[:at])

    def submit(request: int) -> int:
        requests.append(request)
        return 1 if changed and len(requests) == at + 1 else request

    played = play_live(teacher, {}, actor, env, level, submit, 478, 489)
    assert played["clear"] and played["changed"] == changed
    assert decode(played["actions"])[:at] == route[:at]
    assert played["detected_at"] == (at if changed else -1)
    if changed:
        assert len(requests) == at + 1 and requests[-1] == 5
        assert int(played["actions"][at]) == 1
        assert played["proposal"] == "tracking" and 1 < played["simulations"] <= 16
    else:
        assert decode(played["actions"]) == route
        assert played["simulations"] == played["probes"] == 0 and played["state"] is None
    check = start(level)
    assert idle(check, 219, True)
    actions = decode(played["actions"])
    observed = roll(None, level, [check], len(actions), overrides=[actions], render=True)[0]
    for k in ("outcome", "ram", "frames", "ending_frames", "peak"):
        assert played[k] == observed[k]


def test_mismatch_on_last_input_does_not_spend_a_simulation_after_the_cutoff() -> None:
    policy = scripted(bytes([0]))
    result = play_live(policy, {}, policy, start((1, 1)), (1, 1), lambda _: 1, 0, 1)
    assert result["changed"] and result["simulations"] == 0
    assert result["actions"] == "1" and result["outcome"] == "cutoff" and result["discounted_return"] is None


def test_precontrol_death_record_lost_terminal_ram_and_the_empty_input_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mario_rl.mcts.rollout import play_trials
    from mario_rl.training.interventions import Trial
    from scripts import play_recovery

    policy = scripted(b"")
    trial = Trial((1, 2), 391)
    expected = play_trials(policy, [trial], render=True)[0]
    assert expected["outcome"] == "before control"
    monkeypatch.setattr(play_recovery, "equipment", lambda *args: (policy, policy, {}))
    cfg = {"teacher": "a", "actor": "b", "memory": "c", "seed": 1, "cap": 1100}
    observed = play_recovery.one(tmp_path, tmp_path, tmp_path, tmp_path, cfg, trial)
    assert {k: observed.get(k) for k in expected} == expected
    assert observed["simulations"] == 0 and observed["snapshot_cpu"] == 0
