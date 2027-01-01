"""Audit the raw records in a completed training directory with make verify."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from mario_rl.evaluate import STARTS
from mario_rl.evaluate import report
from mario_rl.game import LEVELS
from mario_rl.policy import ACTIONS
from mario_rl.policy import histories
from mario_rl.policy import observe
from mario_rl.runtime import MILESTONE
from mario_rl.targets import Targets
from mario_rl.trajectories import Result

pytestmark = pytest.mark.skipif(not os.environ.get("MARIO_RUN"), reason="requires a complete training run")


def test_a_flag_without_a_real_transition_does_not_count_as_a_win() -> None:
    run = Path(os.environ["MARIO_RUN"])
    path = run / "evaluation"
    summary = json.loads((path / "summary.json").read_text())
    rows = json.loads((path / "starts.json").read_text())
    for row in rows:
        row["level"] = tuple(row["level"])
        assert row["clear"] and row["ending_frames"] > 0, (row["level"], row["delay"], row["outcome"])
        assert len(row["actions"]) == row["decisions"]
    verified = report(rows, STARTS)
    assert verified["perfect_levels"] == 32
    assert verified["levels"] == summary["levels"]
    assert verified["clears"] == summary["clears"] == 10112
    assert hashlib.sha256((run / "policy.pt").read_bytes()).hexdigest() == summary["checkpoint_sha256"]


def test_all_live_campaign_frames_including_pipes_and_ending_are_counted() -> None:
    run = Path(os.environ["MARIO_RUN"])
    timing = json.loads((run / "timing.json").read_text())
    assert sum(stage["frames"] for stage in timing["stages"]) == timing["frames"]
    assert timing["frames"] >= MILESTONE
    assert 0 < timing["milestones_seconds"]["ten_million_frames"] < timing["wall_seconds"]
    stage = next(s for s in timing["stages"] if s["name"] == "one-life games")
    campaigns = json.loads((run / "evaluation" / "campaigns.json").read_text())
    assert len(campaigns) == 2
    frames = 0
    for delay, game in enumerate(campaigns):
        assert tuple(tuple(row["level"]) for row in game) == LEVELS
        for i, row in enumerate(game):
            assert row["delay"] == (delay if i == 0 else 0)
            assert row["clear"]
            assert row["live_frames"] == sum(row[k] for k in ("delay", "entry_frames", "frames", "ending_frames"))
            frames += row["live_frames"]
    assert frames == stage["frames"] == stage["rendered"]


@pytest.mark.parametrize(("directory", "tag"), [("trees", "initial"), ("feedback", "feedback")])
def test_every_simulation_including_revisits_contributes_its_entire_continuation(directory: str, tag: str) -> None:
    run = Path(os.environ["MARIO_RUN"])
    stats = json.loads((run / f"{tag}-search.json").read_text())
    counts = np.zeros(len(Result), np.int64)
    samples = np.zeros_like(counts)
    for path in (run / directory).rglob("*.npz"):
        with np.load(path) as data:
            labels = data["result"]
            lengths = np.diff(data["offset"])
            for i, parent in enumerate(data["parent"]):
                if parent >= 0:
                    lengths[i] += lengths[parent]
            spans = lengths[data["leaf"]]
            np.testing.assert_array_equal(data["span"], spans)
            counts += np.bincount(labels, minlength=len(Result))
            np.add.at(samples, labels, spans)
    assert stats["epochs"]
    for result in Result:
        label = result.name.lower()
        assert stats["rollouts"][label] == counts[result] > 0
        assert stats["loss_mass"][label] == pytest.approx(0.25)
        assert all(epoch["sampled"][label] == samples[result] for epoch in stats["epochs"])


def test_after_123_probe_wins_a_large_imitation_update_lost_every_level() -> None:
    points = json.loads((Path(os.environ["MARIO_RUN"]) / "rewards.json").read_text())
    clears = [p["clears"] for p in points if p["phase"] == "Pretraining"]
    first = next(i for i, value in enumerate(clears) if value)
    assert min(clears[first:]) > 0


def test_one_conflicting_move_dropped_the_rest_of_a_faster_selfplay_win() -> None:
    run = Path(os.environ["MARIO_RUN"])
    name = "1-3-000.npz"
    teacher, alternate = run / "practice" / name, run / "selfplay" / name
    with np.load(teacher) as before, np.load(alternate) as after:
        a, b = before["actions"], after["actions"]
        assert len(b) < len(a)
        fork = int(np.flatnonzero(a[: len(b)] != b)[0])
        np.testing.assert_array_equal(before["ram"][fork], after["ram"][fork])
        past = histories(b.tobytes())
        state = observe(after["ram"], past)
        new = fork + 1
        data = Targets.load([teacher], [alternate], "cpu")
        np.testing.assert_array_equal(data.actions[: len(a)].numpy(), a)
        keep = (data.past.numpy() == past[new]) & (data.state.numpy() == state[new]).all(axis=1)
        assert data.actions.numpy()[keep].tolist() == [b[new]]


@pytest.mark.parametrize("delay", range(312, 316))
def test_four_missed_openings_have_verified_targets_after_trying_every_first_button(delay: int) -> None:
    run = Path(os.environ["MARIO_RUN"])
    filename = f"1-2-{delay:03d}.npz"
    with np.load(run / "feedback" / "openings" / filename) as trials, np.load(run / "openings" / filename) as target:
        assert len(trials["roots"]) == 1
        first = trials["actions"][trials["offset"][:-1]]
        np.testing.assert_array_equal(np.sort(first), np.arange(ACTIONS))
        won = trials["result"] == Result.WIN
        assert won.any() and not won.all()
        assert target["actions"][0] in first[trials["leaf"][won]]
