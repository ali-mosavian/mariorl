"""First-life collection and corrective targets under interrupted controller sequences."""

import os
import sys
from pathlib import Path

import pytest

from smb3.collect import Start
from smb3.collect import Trial
from smb3.collect import collect
from smb3.coordinator import Queue
from smb3.game import RUN
from smb3.game import Console
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.scenarios import MISTAKES
from smb3.scenarios import TRAIN_DELAYS
from smb3.traces import Archive


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
@pytest.mark.parametrize(("options", "count"), [([], 32), (["--attempts", "5"], 5)])
def test_direct_teacher_halved_the_search_budget_and_changed_every_later_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: list[str], count: int
) -> None:
    from smb3 import teacher

    seeds = []

    def dispatch(run: teacher.Run, fn: object, jobs: list[tuple]) -> None:
        seeds.extend(trial.seed for _, trial, _, _ in jobs)
        raise InterruptedError

    monkeypatch.setattr(teacher.Run, "map", dispatch)
    monkeypatch.setattr(sys, "argv", ["teacher", "--out", str(tmp_path / "teacher"), "--seed", "9", *options])
    with pytest.raises(InterruptedError):
        teacher.main()
    assert seeds == list(range(9, 9 + count))


def test_new_training_starts_and_mistakes_never_cross_into_the_blind_set() -> None:
    queue = Queue(100_000, 3, 42, 16)
    trials = [queue.args(i, 1000)[1] for i in range(3 * len(TRAIN_DELAYS) * 2)]
    for course in range(3):
        part = trials[course::3]
        for noisy in (True, False):
            assert {r["delay"] for r in part if (r["mistake"] is not None) == noisy} == set(TRAIN_DELAYS)
    assert set(r["mistake"] for r in trials).isdisjoint(MISTAKES)


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_a_forced_mistake_in_the_middle_of_a_plan_is_never_an_imitation_label() -> None:
    from smb3.targets import expert_steps

    game = Console()
    boot(game)
    course, _ = enter(game)
    start = Start(course, game.save().tobytes())

    class Runner:
        def action(self, state: bytes) -> int:
            return RUN

        def value(self, state: bytes) -> float:
            return 0.0

    row, payload = collect(start, Trial(1, 2, 0, budget=31, simulations=2, mistake=2), Runner())
    live = Archive.unpack(payload).live
    assert row["changed"] and row["frames"] == 31
    assert int(live["frames"].sum()) == 31
    assert len(live) == 8 and live["pad"][2] == 0
    labels = expert_steps(dict(row, result="WIN"), live)
    assert labels.tobytes() == live[:2].tobytes() + live[3:].tobytes()
    assert not expert_steps(dict(row, result="DEATH"), live).size


def test_a_clear_before_the_scheduled_mistake_is_not_a_recovery() -> None:
    from smb3.metrics import scores

    stats = scores(
        [
            dict(result="WIN", course="short", mistake=95, changed=False),
            dict(result="WIN", course="long", mistake=35, changed=True),
            dict(result="DEATH", course="long", mistake=5, changed=True),
        ]
    )
    assert stats["wins"] == 2
    assert stats["recovery"]["trials"] == 2
    assert stats["recovery"]["wins"] == 1
    assert stats["recovery"]["unreached"] == 1
