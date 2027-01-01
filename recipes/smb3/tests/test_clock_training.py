"""An interrupted learner counted the replayed batch twice and timed only the second GPU attempt."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from improve_time import improves
from recipe_io import digest
from recipe_io import read
from time_run import train

from mario_rl.runtime import write_json


def cached(root: Path, bad: bool = False) -> tuple[Path, SimpleNamespace]:
    batch = root / "v01"
    batch.mkdir()
    original = root / "original.pt"
    original.write_bytes(b"old")
    new = batch / "updated.pt"
    new.write_bytes(b"new")
    write_json(batch / "episodes.json", [])
    write_json(batch / "plan.json", dict(sha256=digest(original), turn=1))
    write_json(batch / "results.json", dict(fps=1000, frames=10000, seconds=10, turn=1, visits=1))
    write_json(
        batch / "update.json",
        dict(actor=digest(original), updated=digest(original if bad else new), counts=[1], seed=55),
    )
    os.utime(batch / "plan.json", (100, 100))
    os.utime(batch / "results.json", (110, 110))
    os.utime(batch / "update.json", (125, 125))
    hub = SimpleNamespace(last=1, schedule=dict(time_bonus=0.001, period=10, frames=10000, value_seed=55))
    return original, hub


def test_resume_lost_the_collection_and_restart_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    original, hub = cached(tmp_path)
    train(hub, original, 1)
    report = read(Path("progress.json"))[0]
    assert report["elapsed"] == 25
    assert report["fps"] == 400


def test_resume_could_accept_unrelated_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    original, hub = cached(tmp_path, True)
    with pytest.raises(ValueError, match="checkpoint"):
        train(hub, original, 1)


@pytest.mark.parametrize(
    ("change", "accept"),
    [
        ({"time_left": 102}, True),
        ({"time_left": 99}, False),
        ({"frames": 901, "time_left": 102}, False),
        ({"time_left": None, "result": "DEATH"}, False),
        ({"course": "B", "time_left": 102}, False),
        ({}, False),
    ],
)
def test_a_higher_mean_does_not_buy_a_regression(change: dict, accept: bool) -> None:
    rows = [dict(course=n, result="WIN", time_left=100, frames=900) for n in ("A", "B")]
    before = {r["course"]: r for r in rows}
    assert improves(before, [rows[0] | change, rows[1]]) is accept


def test_policy_training_in_progress_inflated_wins_before_the_next_gate(tmp_path: Path) -> None:
    from time_report import audit

    original, _ = cached(tmp_path)
    zero = tmp_path / "zero"
    zero.mkdir()
    expected = digest(original)
    first = digest(tmp_path / "v01" / "updated.pt")
    write_json(
        zero / "summary.json", dict(sha256=expected, wins=1, trials=1, time_left=100, frames=50, total_reward=1.1)
    )
    row = dict(
        course="A",
        result="WIN",
        delay=0,
        mistake=None,
        changed=False,
        time_left=100,
        start_time=300,
        frames=50,
        interrupted=False,
        reward=1.1,
        time_bonus=0.1,
    )
    write_json(zero / "episodes.json", [row])
    write_json(
        tmp_path / "run.json",
        dict(actor=expected, schedule=dict(rounds=2, roles=["trainer"], frames=10000, period=2, time_bonus=0.001)),
    )
    for turn, actor in enumerate([expected, first], 1):
        folder = tmp_path / f"v{turn:02}"
        folder.mkdir(exist_ok=True)
        write_json(folder / "plan.json", dict(actor_sha256=actor, turn=turn))
        write_json(
            folder / "results.json",
            dict(
                turn=turn,
                frames=10000,
                visits=1,
                live=50,
                fps=1000,
                seconds=10,
                startup=0,
                hosts={"trainer": dict(frames=10000, actor=actor)},
            ),
        )
        write_json(folder / "episodes.json", [row])
        (folder / "updated.pt").write_bytes(b"new")
        write_json(folder / "update.json", dict(actor=actor, updated=first, counts=[1], updates=1, loss=0.2))
        os.utime(folder / "plan.json", (100, 100))
        os.utime(folder / "update.json", (125, 125))
    audit(tmp_path, zero, tmp_path)
    import csv

    courses = list(csv.DictReader((tmp_path / "courses.csv").read_text().splitlines()))
    assert int(courses[0]["wins"]) == read(tmp_path / "summary.json")["wins"] == 1


def test_a_busy_gpu_disconnected_every_worker_after_a_complete_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time_run
    import torch

    monkeypatch.chdir(tmp_path)
    original, hub = cached(tmp_path)
    plan = tmp_path / "v01" / "update.json"
    good = read(plan)
    plan.unlink()
    calls = []

    def learn(folder: Path, actor: Path, seed: int, workers: int) -> None:
        calls.append(seed)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("busy GPU")
        write_json(plan, good)

    monkeypatch.setattr(time_run, "update", learn)
    monkeypatch.setattr("time.sleep", lambda duration: None)
    train(hub, original, 1)
    assert calls == [55, 55]
    assert read(Path("progress.json"))[0]["frames"] == 10000


def test_a_bonus_must_agree_with_the_timer_and_return(tmp_path: Path) -> None:
    from time_run import measured

    row = dict(
        course="A",
        result="WIN",
        delay=0,
        mistake=None,
        interrupted=False,
        start_time=300,
        time_left=100,
        reward=1.1,
        time_bonus=0.2,
    )
    write_json(tmp_path / "episodes.json", [row])
    with pytest.raises(ValueError, match="time bonus"):
        measured(tmp_path, 0.001)


def test_clock_tie_but_fewer_frames_only_wins_without_any_timer_regression() -> None:
    before = {"A": dict(course="A", result="WIN", time_left=220, frames=1275)}
    faster = dict(before["A"], frames=1251)
    assert improves(before, [faster])
    assert not improves(before, [dict(faster, time_left=219)])


def test_policy_chart_shows_faster_gameplay_when_the_timer_does_not_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.figure import Figure
    from time_report import plot

    observed = []

    def capture(figure: Figure, *args: object, **kwargs: object) -> None:
        for axis in figure.axes:
            observed.extend((list(line.get_xdata()), list(line.get_ydata())) for line in axis.lines)

    monkeypatch.setattr(Figure, "savefig", capture)
    values = [
        dict(millions=x, frames=f, ticks=24316, wins=105, trials=105)
        for x, f in [(0, 282707), (94, 282647), (205, 282647)]
    ]
    plot(tmp_path / "reward.png", [dict(millions=205, standard_reward=1.20, mean_reward=0.1)], values)
    assert ([0, 94, 205], [0, 60, 60]) in observed
    assert ([0, 94, 205], [24316, 24316, 24316]) in observed


def test_replayed_time_supersedes_a_false_early_finish_when_selecting_old_routes(tmp_path: Path) -> None:
    from recipe_io import digest
    from recipe_io import read
    from time_routes import alternatives

    from mario_rl.runtime import write_json

    path = tmp_path / "episodes.json"
    old = dict(index=7, course="stage", delay=0, frames=6072, result="WIN", time_left=210, interrupted=False)
    write_json(path, [old])
    earned = dict(start_time=300, time_left=164, time_bonus=0.164, reward=1.164)
    write_json(tmp_path / "rescore.json", dict(source=digest(path), verified=1, updates={"7": earned}))
    pool, _ = alternatives([tmp_path], {"stage": dict(frames=6100, time_left=180)}, True, True)
    assert not pool
    assert read(path) == [old]
    write_json(path, [old | dict(index=5)])
    with pytest.raises(ValueError, match="different"):
        alternatives([tmp_path], {"stage": dict(frames=6100, time_left=180)}, True, True)


def test_resume_copies_only_sealed_sweeps_and_checks_the_retained_checkpoint(tmp_path: Path) -> None:
    from resume_clock import copy_completed

    source = tmp_path / "original"
    source.mkdir()
    cached(source)
    model = source / "v01" / "updated.pt"
    history = [dict(turn=1, actor="v01/updated.pt", sha256=digest(model), review=False)]
    write_json(source / "run.json", dict(actor="actor"))
    write_json(source / "progress.json", history)
    write_json(source / "v01" / "rewards.json", dict(wins=1))
    (source / "v02").mkdir()
    write_json(source / "v02" / "plan.json", dict(turn=2))
    dest = tmp_path / "resumed"
    assert copy_completed(source, dest, None) == history
    assert not (dest / "v02").exists()
    assert read(dest / "progress.json") == history
    write_json(dest / "v01" / "rewards.json", dict(wins=2))
    assert read(source / "v01" / "rewards.json") == dict(wins=1)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint changed"):
        copy_completed(source, tmp_path / "corrupt", 1)


def test_a_long_pause_between_worker_sessions_hid_the_throughput_of_each_leg() -> None:
    from time_report import segments

    batches = [
        dict(frames=90, started=10, ended=40, startup=12),
        dict(frames=70, started=42, ended=50, startup=0),
        dict(frames=120, started=1050, ended=1060, startup=12),
        dict(frames=80, started=1061, ended=1070, startup=0),
    ]
    sections = segments(batches)
    assert [(s["first"], s["last"], s["frames"], s["seconds"], s["fps"]) for s in sections] == [
        (1, 2, 160, 40, 4),
        (3, 4, 200, 20, 10),
    ]
    assert sum(s["seconds"] for s in sections) == 60
