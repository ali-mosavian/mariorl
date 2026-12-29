"""An opening-biased promotion test selected a 67/320 moving policy over a 73/320 parent."""

from __future__ import annotations

from pathlib import Path
import pytest
from mario_rl.training.recovery_eval import digest
from scripts import recovery_self_play as loop


def entry(folder: Path, arm: str, original: int, moving: int, number: int) -> dict:
    item = {"arm": arm, "round": number, "clears": original, "moving": moving}
    dest = loop.location(folder, item)
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "ram.pt"
    file.write_text(arm)
    return {**item, "sha256": digest(file)}


@pytest.mark.parametrize(
    ("mixed", "moving", "expected"), [(130, 57, False), (99, 59, False), (100, 59, True), (123, 58, True)]
)
def test_opening_gains_cannot_hide_a_moving_regression_or_a_combined_tie(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: int, moving: int, expected: bool
) -> None:
    before = entry(tmp_path, "baseline", 100, 58, 0)
    candidate = entry(tmp_path, "risk", mixed, moving, 1)
    monkeypatch.setattr(loop, "qualifies", lambda *args: True)
    result = loop.select(tmp_path / "unused", tmp_path, before, [candidate], 1)
    assert result == (candidate if expected else before)


def test_dying_before_a_planned_change_blocks_promotion_even_with_32_standard_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = entry(tmp_path, "baseline", 100, 58, 0)
    loses = entry(tmp_path, "risk", 131, 85, 2)
    stable = entry(tmp_path, "policy", 125, 64, 2)
    monkeypatch.setattr(loop, "qualifies", lambda *args: True)

    def outcomes(path: Path, jobs: list, stem: Path, workers: int, **kwargs: object) -> list:
        return [{"clear": path.read_text() != "risk" or t.delay != 133} for t in jobs]

    monkeypatch.setattr(loop, "evaluate", outcomes)
    assert loop.select(tmp_path / "unused", tmp_path, before, [loses, stable], 1, clean_delays=[133, 139]) == stable


def test_mixed_training_schedule_verifies_real_motion_and_keeps_the_same_starts_on_resume(tmp_path: Path) -> None:
    from mario_rl.environment.fceumm import advance, idle, start
    from mario_rl.mcts.forecast import motion
    from mario_rl.mcts.rollout import decode
    from mario_rl.training.interventions import Trial
    from mario_rl.training.moving_exploration import mix
    from mario_rl.training.recovery_eval import save

    level = (1, 1)
    plan = (Path(__file__).parents[1] / "fixtures/forecast-1-1.txt").read_text().strip()
    clean = tmp_path / "forecast.json"
    save(clean, {"rows": [{"level": level, "delay": 6, "actions": plan}]})
    jobs = [Trial(level, 6, i, 1, True) for i in range(4)]
    results = mix(jobs, clean, 527, 1)
    assert results == mix(jobs, clean, 527, 2)
    trials, targeted, seconds = results
    assert targeted == 3 and seconds > 0 and len(trials) == 4
    for original, trial in zip(jobs, trials, strict=True):
        assert (trial.level, trial.delay) == (level, 6)
        if trial == original:
            continue
        actor = start(level)
        assert idle(actor, trial.delay, True)
        buttons = decode(plan)
        assert trial.at + 24 <= len(buttons)
        assert not any(advance(actor, b) for b in buttons[: trial.at])
        before = motion(actor)
        assert before.x >= 96 * 256 and (abs(before.vx) >= 8 or before.vy)
        assert actor.player_state == 8
        snapshot = actor.save_state()
        assert not advance(actor, buttons[trial.at])
        goal = motion(actor)
        actor.load_state(snapshot)
        assert trial.button != buttons[trial.at]
        assert advance(actor, trial.button) or motion(actor) != goal
    with pytest.raises(ValueError, match="different"):
        mix(jobs, clean, 528, 1)


def test_an_actor_that_never_moves_cannot_make_its_lost_games_disappear(tmp_path: Path) -> None:
    from mario_rl.training.interventions import Trial
    from mario_rl.training.moving_exploration import mix
    from mario_rl.training.recovery_eval import save

    level = (1, 1)
    clean = tmp_path / "forecast.json"
    save(clean, {"rows": [{"level": level, "delay": 6, "actions": "0" * 35}]})
    jobs = [Trial(level, 6, i, 1, True) for i in range(4)]
    trials, targeted, _ = mix(jobs, clean, 527, 1)
    assert targeted == 0 and trials == jobs


@pytest.mark.parametrize(("after", "number", "start"), [(6, 6, 1), (6, 7, 1), (6, 13, 2), (6, 24, 13)])
def test_resuming_after_a_move_to_later_starts_preserves_old_training_and_the_last_twelve_rounds(
    tmp_path: Path, after: int, number: int, start: int
) -> None:
    from mario_rl.training.recovery_train import training_files
    from mario_rl.training.recovery_eval import save

    save(tmp_path / "movement-protocol.json", {"config": {"after": after}})
    files = training_files(tmp_path, number)
    name = "moving-preservation.npz" if number > after else "preservation.npz"
    assert files[0] == tmp_path / "baseline" / name
    assert files[1:] == [tmp_path / f"round-{i:03d}" / "training.npz" for i in range(start, number + 1)]


def test_long_run_can_train_on_the_recovered_midair_jump_instead_of_another_dead_branch() -> None:
    from mario_rl.environment.fceumm import start
    from mario_rl.mcts.rollout import decode
    from mario_rl.models.level_policy import network
    from mario_rl.training.interventions import Trial
    from mario_rl.training.recovery_data import replay
    from mario_rl.training.recovery_play import play
    import torch

    plan = decode((Path(__file__).parents[1] / "fixtures/tracking-1-1.txt").read_text().strip())
    policy = network(32, "cpu").eval()
    trial = Trial((1, 1), 219, 138, 1)
    opening = iter(plan[: trial.at + 1])

    def first_commands(state: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        result = torch.zeros(len(state), 8)
        result[:, next(opening, 0)] = 1
        return result

    policy.forward = first_commands
    record = play(policy, trial, 478, 16, cap=489, roots=1, forecast=plan, tracking=True)
    assert record["clear"]
    (tree,) = record["trees"]
    assert tree["branches"][tree["chosen"]]["proposal"] == "tracking"
    assert len(tree["branches"]) == sum(tree["visits"]) == 16
    assert decode(record["actions"])[: trial.at + 1] == plan[: trial.at] + bytes([trial.button])
    data = replay(record, start(trial.level), start(trial.level))
    assert data["target"].tolist() == list(decode(record["actions"])[trial.at + 1 :])
