"""Denominators and pairing checks for search, repeat clears and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from mario_rl.mcts.rollout import End
from mario_rl.training.guided_audit import comparison
from mario_rl.training.recovery_eval import by_level
from mario_rl.training.recovery_eval import digest
from scripts import recovery_self_play
from scripts.evaluate_recovery import compare
from scripts.recovery_self_play import paired


def trial(delay: int, actions: str, end: End, requested: int = -1) -> dict:
    submitted = 0 <= requested < len(actions)
    return {
        "level": [1, 1],
        "delay": delay,
        "requested": requested,
        "intended": 2 if submitted else -1,
        "forced": int(actions[requested]) if submitted else -1,
        "changed": submitted and actions[requested] != "2",
        "actions": actions,
        "outcome": end,
        "clear": end == End.WIN,
        "controls_sha256": actions,
        "discounted_return": 100 if end == End.WIN else (-1 if end == End.DEATH else None),
    }


def test_fifty_late_start_deaths_were_missing_from_the_per_level_counts() -> None:
    rows = [trial(d, "", End.EARLY) for d in range(50)] + [trial(1, "4", End.WIN)]
    level, total = by_level(rows)
    for record in (level, total):
        assert record["before_control"] == 50
        assert record["attempts"] == 51 and record["scored"] == 1


def test_a_stalled_preview_falsely_credited_search_with_thirteen_ordinary_clears() -> None:
    plain = [trial(i, "0" * 240 + "4", End.WIN, 5) for i in range(13)]
    actual = [r | {"greedy_outcome": End.STALL, "cpu": 5, "simulations": 32} for r in plain]
    report = paired(plain, actual)
    assert report["plain"] == report["guided"] == 13
    assert report["rescued"] == report["lost"] == 0


def test_repeated_wins_unchanged_inputs_and_divergent_prefixes_are_counted_separately() -> None:
    ref = [trial(1, "023", End.WIN, 1), trial(2, "413", End.DEATH, 1), trial(3, "404", End.DEATH, 1)]
    new = [ref[0], trial(2, "414", End.WIN, 1), trial(3, "104", End.WIN, 1)]
    result = compare(ref, new)
    assert result["clears"] == 3 and result["changed"] == result["recovered"] == 2
    assert result["perfect"] == result["any"] == 1
    assert result["identical_prefix"] == result["recovered_identical"] == 1
    assert result["original_recovered_identical"] == 0


def test_paired_search_rejects_a_different_forced_button() -> None:
    with pytest.raises(ValueError, match="inputs"):
        paired([trial(0, "403", End.WIN, 1)], [trial(0, "443", End.WIN, 1)])


def test_ranking_compares_only_opposite_outcomes_in_the_same_state() -> None:
    stats = comparison([[0.3, 0.2, 0.4], [0.8, 0.8, 0.2], [0.99, 0.99, 0.98]], [[1, 0, -1], [0, 1, -1], [1, 1, 1]])
    assert stats["observed"] == 7 and stats["mixed"] == 2 and stats["rank"] == 0.75


def test_a_candidate_that_lost_the_one_life_game_cannot_displace_a_verified_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def entrant(name: str, score: int, round_id: int) -> dict:
        record = {"arm": name, "round": round_id, "clears": score}
        dest = recovery_self_play.location(tmp_path, record)
        dest.mkdir(exist_ok=True, parents=True)
        weights = dest / "ram.pt"
        weights.write_text(name)
        return {**record, "sha256": digest(weights)}

    base = entrant("baseline", 99, 0)
    safe = entrant("policy", 104, 1)
    loses = entrant("risk", 110, 1)

    def validate(weights: Path, directory: Path, workers: int) -> bool:
        return weights.read_text() == "policy"

    monkeypatch.setattr(recovery_self_play, "qualifies", validate)
    assert recovery_self_play.select(tmp_path, tmp_path, base, [safe, loses], 1) == safe
    assert recovery_self_play.select(tmp_path, tmp_path, base, [loses], 1) == base


def test_a_tie_keeps_the_actor_and_a_changed_checkpoint_cannot_play_another_round(tmp_path: Path) -> None:
    base = tmp_path / "base.pt"
    base.write_text("first checkpoint")
    record = {"round": 0, "clears": 101, "arm": "baseline", "sha256": digest(base)}
    alternative = {"round": 1, "clears": 101, "arm": "risk"}
    assert recovery_self_play.select(base, tmp_path, record, [alternative], 1) == record
    assert recovery_self_play.active(base, tmp_path, record) == base
    base.write_text("other checkpoint")
    with pytest.raises(ValueError, match="changed"):
        recovery_self_play.active(base, tmp_path, record)


def test_audit_lost_the_same_midair_jump_that_tracking_saved_during_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from mario_rl.models.level_policy import network
    from mario_rl.training import guided_audit
    from mario_rl.training.recovery_eval import read

    plan = (Path(__file__).parents[1] / "fixtures/tracking-1-1.txt").read_text().strip()
    at = 138
    assert plan[at] == "5"
    case = {
        "level": [1, 1],
        "delay": 219,
        "actions": plan[:at] + "1" + plan[at + 1 :],
        "forced": 1,
        "requested": at,
        "changed": True,
    }
    config = {"checkpoint": "fixture", "forecast": True, "uniform": False, "simulations": 16, "cap": 489, "seed": 478}

    def fresh_actor(path: Path, sha: str) -> torch.nn.Module:
        prediction = iter(map(int, plan[at:]))
        actor = network(32, "cpu").eval()

        def move(state: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
            scores = torch.zeros(len(state), 8)
            scores[:, next(prediction, 0)] = 1
            return scores

        actor.forward = move
        return actor

    monkeypatch.setattr(guided_audit, "checkpoint", fresh_actor)
    observed = []
    for mode in (False, True):
        dest = tmp_path / str(mode)
        dest.mkdir()
        scores = guided_audit.one(tmp_path / "unused", dest, {**config, "tracking": mode}, case)
        record = read(dest / (scores["start"] + ".json"))
        assert scores["simulations"] == 16 and not scores["alternatives"]
        observed.append(record)
    before, after = observed
    assert before["tree"]["state"] == after["tree"]["state"]
    assert before["tree"]["branches"][:8] == after["tree"]["branches"][:8]
    assert not before["metrics"]["clear"] and after["metrics"]["clear"]
    assert after["metrics"]["selected_plan"] == "tracking"
    assert after["metrics"]["probes"] > before["metrics"]["probes"]
