"""A shorter regenerated route silently omitted the required power-up and broke the next search."""

from __future__ import annotations

from pathlib import Path

import pytest
from curriculum import tasks
from recipe_io import PLANS
from recipe_io import read


def test_a_missing_approach_must_rebuild_its_prerequisites_before_the_first_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    jobs = tasks(read(PLANS / "search.json")["search"]["ch1t"])
    job = next(j for j in jobs if j.get("stop"))
    assert not job.get("path")
    assert any(g.get("suit") for g in job["approach"])
    assert job["approach"][-1]["enter"]


def test_a_stopped_search_saved_its_nearest_miss_under_the_same_name_as_a_real_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mario_rl.runtime import write_json

    monkeypatch.chdir(tmp_path)
    # First Linux rerun, reduced to the fields needed for selecting a predecessor.
    write_json(
        tmp_path / "ch5t" / "episodes.json",
        [
            {"course": "7-fortress-1", "seed": 8380002, "stage": 0, "result": "CUTOFF"},
            {"course": "7-fortress-1", "seed": 8380010, "stage": 1, "result": "CUTOFF"},
        ],
    )
    jobs = tasks(read(PLANS / "search.json")["search"]["ch6t"])
    assert {job["path"] for job in jobs} == {"ch5t/7-fortress-1.8380010.00.route"}


@pytest.mark.parametrize("names", [[], ["7-9"], ["7-7", "7-9", "8-fortress"]])
def test_linux_rerun_left_three_courses_out_of_the_last_imitation_fit(names: list[str]) -> None:
    from curriculum import reserve

    plans = read(PLANS / "search.json")["search"]
    tasks = reserve(plans, names, 14, 8600000)
    assert len(tasks) == 14 * len(names)
    assert {course.partition(":")[0] for _, course in tasks} == set(names)
    if "7-7" in names:
        assert all(p["phase"] == "TIMERS" for p, c in tasks if c.startswith("7-7:"))


def test_refit_requires_a_verified_route_for_every_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from curriculum import require_coverage

    from mario_rl.runtime import write_json

    monkeypatch.chdir(tmp_path)
    missing = Path("verified/remaining.json")
    write_json(missing, ["7-7", "8-fortress"])
    with pytest.raises(ValueError, match="7-7"):
        require_coverage()
    write_json(missing, [])
    require_coverage()
