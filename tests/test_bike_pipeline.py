"""Storage and live play must agree on every requested MCTS visit and its horizon."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from excitebike import evaluate
from excitebike import riding
from excitebike.game import PERIOD
from excitebike.search import SIMULATIONS
from excitebike.targets import samples


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the trained rider")
@pytest.mark.parametrize("depth", [2, 3])
def test_shorter_lookahead_keeps_all_visits_and_trains_the_actual_horizon(tmp_path: Path, depth: int) -> None:
    from excitebike.riding import Lookahead

    model = Path(os.environ["EXCITEBIKE_ACTOR"])
    for part in ("demos", "branches"):
        (tmp_path / part).mkdir()
    rows = riding.episode(model, tmp_path, 0, "A", 1, 0, 10001, plan=Lookahead(depth, ("A1",)))
    assert [row["race"] for row in rows] == ["challenge", "final"]
    files = []
    for row, limit in zip(rows, (depth, 3), strict=True):
        assert row["rollouts"] == row["roots"] * SIMULATIONS
        files.append(tmp_path / "demos" / row["file"])
        with np.load(files[-1]) as demo, np.load(tmp_path / "branches" / row["file"]) as raw:
            assert demo["trace"]["inputs"].shape == (row["roots"], SIMULATIONS, limit, 2)
            assert np.all(demo["visits"].sum(1) == SIMULATIONS)
            assert raw["indices"].shape == (row["roots"], SIMULATIONS, limit)
            assert np.count_nonzero(raw["indices"] >= 0) == row["decisions"]
    data = samples(files, "cpu", course=True, recovery=True)
    split = rows[0]["decisions"]
    assert len(data.branches) == sum(row["decisions"] for row in rows)
    assert int(data.branches[:split, 3].max()) == depth
    assert int(data.branches[split:, 3].max()) == 3


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ROM"), reason="requires the game")
def test_headless_validation_rendered_every_pixel_then_copied_unused_rgb(monkeypatch: pytest.MonkeyPatch) -> None:
    created = []
    start = evaluate.start

    def track(*args: object, **kwargs: object) -> object:
        env = start(*args, **kwargs)
        created.append(env)
        return env

    monkeypatch.setattr(evaluate, "start", track)
    rows = evaluate.play(None, "A", 1, 0)
    assert sum(row["frames"] for row in rows) > PERIOD
    assert len(created) == 1 and not created[0].capture_rgb


def test_slow_workers_could_keep_reclaiming_the_last_stream_while_fast_workers_waited() -> None:
    from excitebike.leases import Dispatch

    pace = Dispatch(10_000_000)
    pace.join("slow", 16, 0)
    pace.join("fast", 32, 0)
    assert pace.slots("fast", 5_000_000, 2_500_000, 70) >= 32
    assert pace.slots("slow", 2_500_000, 2_500_000, 70) >= 16
    assert pace.slots("fast", 7_000_000, 200_000, 90) == 32
    assert pace.slots("slow", 2_800_000, 200_000, 91) == 0
    assert pace.slots("slow", 2_800_000, 200_000, 100) == 16


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires recorded checkpoints")
def test_partially_completed_round_rejects_a_different_lookahead(tmp_path: Path) -> None:
    from excitebike.collect import prepare
    from excitebike.riding import Lookahead

    model = Path(os.environ["EXCITEBIKE_ACTOR"])
    prepare(model, tmp_path, 12000, 42, False, Lookahead(2, ("B3",)))
    prepare(model, tmp_path, 12000, 42, False, Lookahead(2, ("B3",)))
    with pytest.raises(ValueError, match="Incompatible"):
        prepare(model, tmp_path, 12000, 42, False)


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")
def test_chosen_clean_opening_cost_an_extra_16_frames_before_rendered_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    import mario_single_env as native

    from excitebike import game

    for part in ("demos", "branches"):
        (tmp_path / part).mkdir()
    live = game.start("A", 1)
    replay = game.start("A", 1, render=True)
    reference = game.start("A", 1)
    model = riding.actor(Path(os.environ["EXCITEBIKE_ACTOR"]))
    meter = np.zeros(4, np.uint64)
    decide = riding.decide

    def track(*args: object, **kwargs: object) -> tuple[game.Action, bool]:
        action, explored = decide(*args, **kwargs)
        game.Race(reference).play(game.buttons(action))
        meter.fill(0)
        return action, explored

    monkeypatch.setattr(riding, "decide", track)
    native.measure(meter)
    try:
        result, record = riding.ride(
            live, replay, game.Game(game.rom_path()), model, random.Random(5), tmp_path, "one", PERIOD, False
        )
        assert result.frames == record["frames"] == PERIOD
        assert live.search_state() == reference.search_state()
        assert tuple(meter[:2]) == (PERIOD, PERIOD)
    finally:
        native.measure(np.zeros(4, np.uint64))


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")
def test_prefetched_work_is_not_reported_as_extra_cpu_cores(tmp_path: Path) -> None:
    from excitebike.coordinator import Round

    job = Round(Path(os.environ["EXCITEBIKE_ACTOR"]), tmp_path, 10_000_000, 42)
    job.join("one", "one", 16)
    leases = job.poll("one", [], 0, 0, 0)["jobs"]
    assert len(leases) > 16
    host = job.status()["hosts"][0]
    assert host["peak"] == host["slots"] == 16
    assert host["max_pending"] == len(leases)


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")
def test_stream_keeps_the_partial_last_race_and_replays_the_same_blocks(tmp_path: Path) -> None:
    from excitebike.game import rom_path
    from excitebike.riding import Lookahead
    from excitebike.stream import Pipeline
    from mario_rl.runtime import Run
    from mario_rl.runtime import write_json

    actor = Path(os.environ["EXCITEBIKE_ACTOR"])
    plan = Lookahead(2)
    folder = tmp_path / "round-01"
    for directory in ("branches", "demos"):
        (folder / directory).mkdir(parents=True)
    records = [
        riding.episode(actor, folder, i, "A", 1, 0, 42 + i, length, plan=plan)
        for i, length in enumerate((24000, 24000, 3009))
    ]
    assert records[-1][-1]["cutoff"] and not records[-1][-1]["first"]
    order = [1, 0, 2]
    write_json(folder / "order.json", order)
    write_json(folder / "races.json", [row for rows in records for row in rows])
    budget = sum(row["frames"] for rows in records for row in rows)
    run = Run(tmp_path, 2, rom_path)
    try:
        stream = Pipeline(run, folder, budget, 1)
        for key in order:
            stream.ready.put(records[key])
        stream.ready.put(None)
        live = list(stream._blocks("cpu"))
        replay = Pipeline(run, folder, budget, 1)
        write_json(folder / "order.json", [1, 0, 0, 2])
        with pytest.raises(ValueError, match="order"):
            replay.replay()
        assert replay.ready.empty()
        write_json(folder / "order.json", order)
        replay.replay()
        replay.ready.put(None)
        restored = list(replay._blocks("cpu"))
        assert len(stream.timings) == len(live) == 2
        assert sum(t["frames"] for t in stream.timings) == budget
        for t in stream.timings:
            assert t["prepare"] <= t["ready"] <= t["transfer"] <= t["train"] <= t["finish"]
        assert sorted(i for block in live for i in block.episodes) == [0, 1, 2]
        assert sum(len(block.data.branches) for block in live) == sum(
            row["decisions"] for rows in records for row in rows
        )
        for a, b in zip(live, restored, strict=True):
            assert a.episodes == b.episodes
            assert a.data.counts == b.data.counts
            for key in ("branches", "values", "weights", "expert"):
                np.testing.assert_array_equal(getattr(a.data, key), getattr(b.data, key))
    finally:
        run.close()


def test_scheduling_long_campaigns_first_must_preserve_suite_order() -> None:
    from collections.abc import Iterable
    from types import SimpleNamespace

    groups = {"standard": [(1,), (2,)], "delays": [(3,)], "campaigns": [(4,), (5,)]}
    scheduled = []

    def record_order(fn: object, jobs: Iterable[tuple]) -> list:
        scheduled.extend(jobs)
        return [[item] for item in scheduled]

    results = evaluate.trials(SimpleNamespace(map=record_order), groups)
    assert scheduled[:2] == groups["campaigns"]
    assert list(results) == list(groups)
    assert results == {k: [[item] for item in v] for k, v in groups.items()}
