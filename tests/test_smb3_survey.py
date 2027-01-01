"""Running out of physical frames must not discard finished rollouts or invent a clear."""

import json
import os
import time
from pathlib import Path

import mario_single_env as native
import numpy as np
import pytest

from mario_rl.outcomes import Result
from smb3.atlas import starts
from smb3.search import SIMULATIONS
from smb3.targets import read_trace


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_physical_quota_keeps_guided_visits_and_replay_but_no_unverified_recoveries(tmp_path: Path) -> None:
    import torch

    from smb3.policy import Network
    from smb3.survey import Settings
    from smb3.survey import sample

    model = tmp_path / "policy.pt"
    torch.manual_seed(7)
    torch.save(Network().state_dict(), model)
    (tmp_path / "traces").mkdir()
    start = starts((1,))[0]
    settings = Settings(45, SIMULATIONS, 0, 1, limit=480)
    job = sample(start, 0, 60000, settings, tmp_path, checkpoint=model)
    assert job["used"] == 60000
    complete = [r for r in job["rows"] if not r["interrupted"]]
    assert complete[0]["delay"] == 0 and complete[0]["mistake"] is None
    assert any(r["changed"] for r in complete)
    assert all(r["counts"][key] for r in complete for key in ("policy", "explore", "values"))
    assert not any(r["counts"].get("rewinds") for r in job["rows"])
    for row in job["rows"]:
        data = read_trace(tmp_path, row)
        assert bool(len(data.live)) != row["interrupted"]
        assert row["rendered"] >= row["frames"] + row["transition"]


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_limit_after_forced_action_does_not_count_an_unverified_recovery(tmp_path: Path) -> None:
    from smb3.game import RUN
    from smb3.survey import Settings
    from smb3.survey import attempt

    class Runner:
        def action(self, state: bytes) -> int:
            return RUN

        def value(self, state: bytes) -> float:
            return 0.0

    start = starts((1,))[0]
    (tmp_path / "traces").mkdir()
    budget = native.FrameBudget(1600)
    row = attempt(start, 0, 0, Settings(45, SIMULATIONS, 0, 1), tmp_path, budget, guide=Runner(), mistake=1)
    assert row and row["interrupted"] and row["counts"]["mistake"] == 1
    assert not row["changed"]
    data = read_trace(tmp_path, row)
    assert len(data.visits) and not len(data.live)


def test_remainders_are_spent_once_and_each_course_has_one_owner() -> None:
    from smb3.survey import partition

    weights = [3, 5, 1, 0, 3, 2, 1]
    parts = partition(101, weights, [4, 2, 1])
    tasks = [job for part in parts for job in part]
    assert [len(part) for part in parts] == [3, 2, 1]
    assert sorted(i for i, _ in tasks) == [0, 1, 2, 4, 5, 6]
    assert sum(frames for _, frames in tasks) == 101
    for i, frames in tasks:
        assert abs(frames - weights[i] / sum(weights) * 101) < 1


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_interrupted_rollout_keeps_completed_alternatives_without_unverified_actions(tmp_path: Path) -> None:
    from smb3.survey import Settings
    from smb3.survey import sample

    levels = starts((1,))
    counter = np.zeros(4, np.uint64)
    native.measure(counter)
    (tmp_path / "traces").mkdir()
    try:
        job = sample(levels[0], 0, 333, Settings(42, SIMULATIONS, 240, len(levels)), tmp_path)
        assert job["used"] == counter[0] == 333
        assert job["rendered"] == counter[1] == 0
        (row,) = job["rows"]
        data = read_trace(tmp_path, row)
        assert row["result"] == Result.CUTOFF.name and row["interrupted"]
        assert len(data.visits) and not len(data.live)
        assert set(data.paths()[0]) == set(range(len(data.steps)))
    finally:
        native.measure(np.zeros(4, np.uint64))


def test_primary_imitation_route_is_a_real_clear_not_a_cutoff_or_a_faster_delayed_run() -> None:
    from smb3.dataset import prioritize

    rows = [
        dict(course="a", index=i, delay=delay, frames=frames, result=outcome)
        for i, (delay, frames, outcome) in enumerate([(0, 0, "CUTOFF"), (2, 10, "WIN"), (0, 20, "WIN"), (0, 30, "WIN")])
    ]
    prioritize(rows)
    assert [r["index"] for r in rows if r.get("primary")] == [2]
    assert not any(r.get("campaign") for r in rows)


def test_shorter_recovery_cannot_displace_a_complete_primary_route() -> None:
    from smb3.dataset import prioritize

    base = dict(course="a", delay=0, result="WIN")
    repair = dict(base, index=1, frames=48, changed=True)
    route = dict(base, index=2, frames=60, changed=False)
    prioritize([repair, route])
    assert route.get("primary") and not repair.get("primary")


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_resuming_a_failed_run_must_verify_the_original_opening_and_charge_both_plays() -> None:
    from mario_single_env import FrameBudget

    from smb3.collect import Trial
    from smb3.collect import buttons
    from smb3.collect import collect
    from smb3.game import RUN
    from smb3.traces import Archive

    start = starts((1,))[0]
    opening = bytes([RUN] * 24)
    meter = FrameBudget(10000)
    row, payload = meter.run(lambda: collect(start, Trial(0, 42, 0), None, teacher_plans=1, opening=opening))
    data = Archive.unpack(payload)
    data.check(row)
    assert buttons(data.live).startswith(opening)
    assert meter.rendered == row["frames"] > len(opening)
    assert meter.used > meter.rendered + len(opening)


def test_transit_in_a_five_screen_room_looked_like_4082_pixels_of_progress() -> None:
    from smb3.dataset import distances

    # Encoded observations from a World 4 fortress, before a door and during the pipe transition.
    states = np.array(
        [
            [87, 121, 144, 192, 0, 208, 128, 0, 128, 145, 31, 0, 0, 0, 0, 16, 160, 0, 208, 144, 88],
            [255, 98, 32, 232, 0, 150, 120, 255, 136, 104, 0, 0, 0, 255, 0, 64, 64, 0, 112, 240, 20],
        ],
        dtype=np.uint8,
    )
    assert distances(states).tolist() == [1401, -1]


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_last_partial_greedy_play_is_charged_but_not_scored_as_a_loss(tmp_path: Path) -> None:
    import torch

    from mario_rl.runtime import Run
    from smb3.benchmark import check
    from smb3.game import rom_path
    from smb3.policy import Network

    start = starts((1,))[0]
    policy = tmp_path / "policy.pt"
    torch.save(Network().state_dict(), policy)
    run = Run(tmp_path, 1, rom_path)
    try:
        assert check(run, [(policy, start, 1, None, 100)], 13) == []
        assert run.meter[:2].tolist() == [13, 13]
    finally:
        run.close()


def test_timed_merge_excludes_prestart_frames_and_rejects_repeated_worker_slots() -> None:
    from smb3.dataset import window_totals

    host = dict(start=10, seconds=5, setup=7, frames=100, rendered=5, slots=2, workers=1, settings={}, offset=0)
    first = dict(host, reports=[dict(slot=0, frames=100, rendered=5)])
    second = dict(host, offset=1, reports=[dict(slot=1, frames=100, rendered=5)])
    result = window_totals([first, second])
    assert result["frames"] == 200 and result["fps"] == 40
    with pytest.raises(ValueError):
        window_totals([first, first])


@pytest.mark.skipif(native.cpu_jit or not os.environ.get("SMB3_ROM"), reason="Requires an interpreter build and ROM")
def test_timed_collection_refuses_to_measure_an_interpreter_as_jit(tmp_path: Path) -> None:
    from smb3.survey import Settings
    from smb3.timed import worker

    with pytest.raises(RuntimeError, match="JIT-enabled"):
        worker([starts((1,))[0]], 0, 1, Settings(42, SIMULATIONS, 1, 1), tmp_path, time.time(), 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not native.cpu_jit or not os.environ.get("SMB3_ROM"), reason="Requires a JIT build and ROM")
def test_one_bad_replay_stopped_a_worker_and_lost_the_whole_hosts_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from smb3 import collect
    from smb3 import timed
    from smb3.overworld import Course
    from smb3.survey import Settings
    from smb3.survey import attempt

    level = starts((1,))[0]
    verify = collect.verify
    calls = 0

    def diverge_once(
        start: bytes, course: Course, inputs: bytes, expected: np.ndarray, **options: object
    ) -> tuple[bool, bytes, bytes]:
        nonlocal calls
        calls += 1
        if calls == 1:
            expected[0] ^= 1
        return verify(start, course, inputs, expected, **options)

    def two_attempts(*args: object) -> dict | None:
        return attempt(*args) if calls < 2 else None

    monkeypatch.setattr(collect, "verify", diverge_once)
    monkeypatch.setattr(timed, "attempt", two_attempts)
    (tmp_path / "traces").mkdir()
    report = timed.worker([level], 0, 1, Settings(42, SIMULATIONS, 1, 1), tmp_path, time.time(), 30)
    rejected, accepted = map(json.loads, (tmp_path / "worker-0.jsonl").read_text().splitlines())
    assert rejected["rejected"] and rejected["seed"] == 42 and rejected["course"] == level.course.name
    assert not (tmp_path / "traces/0.z").exists()
    assert accepted["seed"] == 43 and len(read_trace(tmp_path, accepted).visits)
    assert report["frames"] == rejected["used"] + accepted["used"]
    assert report["rendered"] == rejected["rendered"] + accepted["rendered"]
    assert timed.save_episodes(tmp_path) == [rejected]
    assert json.loads((tmp_path / "episodes.json").read_text()) == [accepted]
