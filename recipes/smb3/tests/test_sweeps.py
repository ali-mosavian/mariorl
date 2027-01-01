"""Short frame quotas gave the longest courses no complete games. Extra trials follow actual clear times."""

from __future__ import annotations

from pathlib import Path

import pytest
from distributed import Hub
from recipe_io import read
from sweeps import Sweeps
from time_run import train

from mario_rl.runtime import write_json


def settings() -> dict:
    return dict(
        roles=["one", "two"],
        streams=[1, 1],
        rates=[[10, 5]],
        seed=42,
        stride=400,
        frames=10000,
        simulations=16,
        limit=12000,
        period=10,
        rounds=1,
        time_bonus=0.001,
        value_seed=54,
        sweep=dict(extra_fraction=0.25, history=5),
    )


def test_two_hosts_starved_long_levels_even_after_repeated_frame_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zero = tmp_path / "zero"
    zero.mkdir()
    folder = tmp_path / "training"
    folder.mkdir()
    monkeypatch.chdir(folder)
    names = ["brief", "slow", "quick", "longest"]
    write_json(
        zero / "episodes.json",
        [dict(course=name, result="WIN", frames=n) for name, n in zip(names, [120, 680, 200, 1300], strict=True)],
    )
    actor = tmp_path / "actor.pt"
    actor.write_bytes(b"fixture")
    with Hub(("127.0.0.1", 0), "", settings(), [], 1) as hub:
        hub.names = names
        hub.arrived.set()

        class Dispatched(Exception):
            pass

        def snapshot() -> dict:
            raise Dispatched

        monkeypatch.setattr(hub, "complete", snapshot)
        with pytest.raises(Dispatched):
            train(hub, actor, 1)
    tasks = read(Path("v01/plan.json"))["tasks"]
    jobs = [key for part in tasks.values() for key, _ in part]
    assert sorted(key % len(names) for key in jobs) == [0, 1, 2, 3, 3]
    assert len(set(jobs)) == 5


def trials(plan: Sweeps, turn: int) -> list[dict]:
    cfg, _, tasks = plan.assign(turn)
    return [
        dict(
            **spec,
            course=plan.names[key % len(plan.names)],
            index=key,
            seed=cfg.seed + key,
            result="WIN",
            frames=100,
            used=3000,
            interrupted=False,
        )
        for jobs in tasks.values()
        for key, spec in jobs
    ]


def test_extras_follow_winning_gameplay_and_new_policy_not_compute_cost_or_deaths() -> None:

    base = {k: dict(frames=f, result="WIN") for k, f in zip("abcd", (75, 20, 90, 110), strict=True)}
    manager = Sweeps(list(base), settings(), base)
    rows = trials(manager, 1)
    assert [r["course"] for r in rows if r["extra"]] == ["d"]
    for row in rows:
        if row["course"] == "a":
            row.update(frames=200)
        if row["course"] == "b":
            row.update(frames=800, used=4000000, result="DEATH")
    manager.check(rows, 1)
    assert manager.length("b") == 20
    assert [r["course"] for r in trials(manager, 2) if r["extra"]] == ["a"]
    manager.set_policy(base | {"a": dict(frames=5, result="WIN")})
    assert [r["course"] for r in trials(manager, 3) if r["extra"]] == ["d"]


@pytest.mark.parametrize("error", ["interrupted", "duplicate", "wrong start", "missing", "wrong course"])
def test_failed_and_stalled_games_count_but_cut_short_or_mismatched_trials_cannot_finish_a_sweep(error: str) -> None:

    plan = Sweeps(list("abcd"), settings(), {k: dict(frames=50, result="WIN") for k in "abcd"})
    rows = trials(plan, 1)
    rows[0]["result"] = "STALL"
    rows[1]["result"] = "DEATH"
    if error == "interrupted":
        rows[0]["interrupted"] = True
    elif error == "duplicate":
        rows[-1] = rows[0]
    elif error == "wrong start":
        rows[1]["delay"] = 11
    elif error == "wrong course":
        rows[0]["course"] = "missing"
    else:
        rows.pop()
    with pytest.raises(ValueError):
        plan.check(rows, 1)


def test_full_sweeps_give_all_courses_identical_start_conditions_before_extra_attempts() -> None:

    from smb3.scenarios import TRAIN_DELAYS
    from smb3.scenarios import TRAIN_MISTAKES

    base = {str(i): dict(frames=20 + i, result="WIN") for i in range(105)}
    p = settings() | dict(streams=[32, 16])
    plan = Sweeps(list(base), p, base)
    seeds = set()
    seen = set()
    for turn in range(1, 51):
        rows = trials(plan, turn)
        starts = [r for r in rows if not r["extra"]]
        assert len(rows) == 131 and {r["course"] for r in starts} == set(base)
        assert len({(r["delay"], r["mistake"]) for r in starts}) == 1
        assert all(
            r["delay"] in TRAIN_DELAYS and (r["mistake"] is None or r["mistake"] in TRAIN_MISTAKES) for r in rows
        )
        seen.add(starts[0]["delay"])
        seeds.update(r["seed"] for r in rows)
        plan.check(rows, turn)
    assert seen == set(TRAIN_DELAYS)
    assert len(seeds) == 50 * 131


def test_a_long_game_can_exceed_the_old_physical_grant_and_still_get_verified(tmp_path: Path) -> None:
    import os

    import torch
    from sweeps import play_trial

    from smb3.atlas import starts
    from smb3.policy import Network
    from smb3.survey import Settings
    from smb3.targets import read_trace

    if not os.environ.get("SMB3_ROM"):
        pytest.skip("SMB3_ROM not set")
    model = tmp_path / "policy.pt"
    torch.manual_seed(7)
    torch.save(Network().state_dict(), model)
    (tmp_path / "traces").mkdir()
    level = starts((1,))[0]
    spec = dict(delay=0, mistake=None, extra=True)
    job = play_trial(level, 1, spec, Settings(45, 16, 0, 1, limit=480, time_bonus=0.001), tmp_path, model)
    (row,) = job["rows"]
    assert row["used"] == job["used"] > 333 and row["rendered"] >= row["frames"] > 0
    assert not row["interrupted"] and row["extra"]
    assert row["frames"] == read_trace(tmp_path, row).live["frames"].sum()
    assert row["result"] in ("WIN", "DEATH", "CUTOFF", "STALL")


@pytest.mark.parametrize(
    ("before", "after", "due"), [(0, 95, False), (95, 104, True), (104, 109, False), (499, 510, True)]
)
def test_policy_is_reviewed_after_crossing_the_frame_threshold_even_when_sweeps_vary(
    before: int, after: int, due: bool
) -> None:
    from progress import review_due

    assert review_due(dict(frames=10, period=10, rounds=50, sweep={}), before, after) == due


def test_allocation_report_shows_why_a_changed_clear_length_earned_an_extra_trial() -> None:
    base = {name: dict(frames=f, result="WIN") for name, f in zip("abcd", (75, 20, 90, 110), strict=True)}
    manager = Sweeps(list(base), settings(), base)
    rows = trials(manager, 1)
    first = manager.allocation(1)
    assert first[0]["course"] == "d" and first[0]["median_recent"] is None
    for row in rows:
        if row["course"] == "a":
            row["frames"] = 200
    manager.check(rows, 1)
    manager.set_policy(base | {"a": dict(frames=80, result="WIN")})
    second = manager.allocation(2)
    assert second[0] == dict(
        sweep=2, rank=1, course="a", policy_frames=80, median_recent=200, ranking_frames=140, extra=1
    )
    assert {r["course"] for r in second if r["extra"]} == {r["course"] for r in trials(manager, 2) if r["extra"]}
    assert first[0]["policy_frames"] == 110


def test_rejoining_at_a_later_sweep_dropped_worker_startup_frames(tmp_path: Path) -> None:
    actor = tmp_path / "actor.pt"
    actor.write_bytes(b"fixture")
    plan = settings()
    base = {k: dict(frames=80, result="WIN") for k in "abcd"}
    sweeps = Sweeps(list(base), plan, base)
    with Hub(("127.0.0.1", 0), "", plan, [], 30) as hub:
        hub.names = list(base)
        hub.setup.update(one=101, two=203)
        hub.arrived.set()
        for turn, expected in [(11, 304), (12, 0)]:
            folder = tmp_path / f"v{turn}"
            hub.begin(turn, folder, actor, sweeps.assign(turn))
            assert read(folder / "plan.json")["setup"] == expected


def test_stopping_for_an_engine_change_preserves_the_original_sweep_budget_and_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from recipe_io import digest

    root = tmp_path / "training"
    folder = root / "v01"
    folder.mkdir(parents=True)
    (tmp_path / "zero").mkdir()
    monkeypatch.chdir(root)
    config = settings()
    config["rounds"] = 50
    base = {course: dict(course=course, frames=100, result="WIN") for course in "abcd"}
    write_json(tmp_path / "zero/episodes.json", list(base.values()))
    plan = Sweeps(list(base), config, base)
    rows = trials(plan, 1)
    for r in rows:
        r.update(start_time=300, time_left=100, time_bonus=0.1, reward=1.1)
    actor = root / "start.pt"
    actor.write_bytes(b"first")
    updated = folder / "updated.pt"
    updated.write_bytes(b"new")
    write_json(folder / "plan.json", dict(sha256=digest(actor)))
    write_json(folder / "episodes.json", rows)
    write_json(folder / "results.json", dict(fps=1000, frames=15000, turn=1, visits=5))
    write_json(
        folder / "update.json",
        dict(actor=digest(actor), updated=digest(updated), seed=config["value_seed"], counts=[5]),
    )
    import os

    os.utime(folder / "plan.json", (100, 100))
    with Hub(("127.0.0.1", 0), "", config, [], 50) as hub:
        hub.names = list(base)
        train(hub, actor, 1, through=1)
        assert hub.finished.is_set()
    result = read(root / "progress.json")
    assert len(result) == 1 and result[0]["frames"] == 15000 and not result[0]["review"]
    assert config["rounds"] == 50 and result[0]["sha256"] == digest(updated)
