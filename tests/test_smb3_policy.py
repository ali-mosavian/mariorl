"""Acceptance checks on an independently trained policy with full rendering."""

import os
from pathlib import Path

import pytest

from smb3.evaluate import continuous
from smb3.teacher import starts

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(key) for key in ("SMB3_ROM", "SMB3_POLICY", "SMB3_TEACHER")),
    reason="Set SMB3_ROM, SMB3_TEACHER and SMB3_POLICY to verify a trained model",
)


def test_one_missing_jump_in_thousands_of_decisions_cost_the_campaign(monkeypatch: pytest.MonkeyPatch) -> None:
    from smb3 import evaluate
    from smb3.game import Console

    console = Console(render=True)
    step = console.step
    frames = 0

    def count(button: int) -> None:
        nonlocal frames
        step(button)
        frames += 1

    def no_search(*args: object) -> None:
        pytest.fail("A greedy campaign read or restored a save state")

    monkeypatch.setattr(console, "step", count)
    monkeypatch.setattr(console, "save", no_search)
    monkeypatch.setattr(console, "restore", no_search)
    monkeypatch.setattr(evaluate, "Console", lambda *, render: console)
    result = continuous(Path(os.environ["SMB3_POLICY"]))
    assert result["frames"] == frames
    expected = [s.course.name for s in starts(Path(os.environ["SMB3_TEACHER"]))]
    assert [r["course"] for r in result["courses"] if r["result"] == "WIN"] == expected
    assert result["completed"]


def test_consolidating_the_campaign_lost_most_of_the_other_verified_starts() -> None:
    import json

    from smb3.evaluate import play
    from smb3.scenarios import CHECK

    folder = Path(os.environ["SMB3_TEACHER"])
    if not (folder / "episodes.json").exists():
        pytest.skip("Requires the verified teacher results")
    seen = {
        (r["course"], r["delay"]) for r in json.loads((folder / "episodes.json").read_text()) if r["result"] == "WIN"
    }
    policy = Path(os.environ["SMB3_POLICY"])
    for level in starts(folder):
        for delay in CHECK:
            if (level.course.name, delay) in seen:
                row = play(policy, level, delay, None)
                assert row["result"] == "WIN", row


@pytest.mark.parametrize(("course", "seed"), [("1-6", 3006), ("1-4", 3003)])
def test_short_horizon_search_abandoned_a_winning_policy_and_fell_in_a_pit(course: str, seed: int) -> None:
    from smb3.collect import Trial
    from smb3.collect import collect
    from smb3.policy import actor

    level = next(s for s in starts(Path(os.environ["SMB3_TEACHER"])) if s.course.name == course)
    row, _ = collect(level, Trial(0, seed, 0), actor(Path(os.environ["SMB3_POLICY"])))
    assert row["counts"]["values"] and row["counts"]["explore"]
    assert row["result"] == "WIN", row
