"""Per-level rates must count every completed trial, including zero-clear levels."""

from pathlib import Path

from mario_rl.core.level_rates import LevelRates


def test_repeated_levels_keep_their_own_denominators_across_updates(tmp_path: Path) -> None:
    path = tmp_path / "levels.csv"
    rates = LevelRates()
    rates.record((1, 2), False)
    rates.record((2, 2), False)
    rates.write(path)
    rates.record((1, 1), True)
    rates.record((1, 2), True)
    rates.record((1, 2), False)
    rates.write(path)
    assert path.read_text().splitlines() == [
        "level,clears,attempts,clear_pct",
        "1-1,1,1,100.00",
        "1-2,1,3,33.33",
        "2-2,0,1,0.00",
    ]


def test_distributed_totals_count_fresh_wins_once_across_workers_and_flushes(tmp_path: Path) -> None:
    from mario_rl.core.level_rates import Attempt
    from mario_rl.core.level_rates import AttemptLog
    from mario_rl.core.level_rates import DistributedRates

    workers = [AttemptLog(tmp_path, i) for i in range(2)]
    totals = DistributedRates(tmp_path)
    workers[0].record(52, Attempt(1, 1, 0, 1, 0, 315, 31.5, -12, False))
    workers[0].record(430, Attempt(1, 1, 1, 0, 0, 3161, 32, 490, True))
    workers[0].flush()
    totals.refresh()
    assert (tmp_path / "levels.csv").read_text().splitlines()[-1] == "1-1,0,1,0.00"
    workers[1].record(440, Attempt(1, 1, 1, 0, 0, 3161, 30, 490, False))
    workers[0].record(2000, Attempt(1, 2, 0, 0, 1, 1400, 3.5, -1, False))
    for worker in workers:
        worker.flush()
    totals.refresh()
    totals.refresh()
    assert (tmp_path / "levels.csv").read_text().splitlines()[1:] == ["1-1,1,2,50.00", "1-2,0,1,0.00"]


def test_identical_wins_count_as_two_clears_but_one_set_of_controls(tmp_path: Path) -> None:
    path = tmp_path / "levels.csv"
    rates = LevelRates()
    rates.record((1, 1), True, sequence="a")
    rates.record((1, 1), True, sequence="a")
    rates.record((1, 1), False, sequence="b")
    rates.record((1, 2), True, sequence="a")
    rates.record((1, 2), True, sequence="b")
    rates.write(path)
    assert path.read_text().splitlines() == [
        "level,clears,attempts,clear_pct,winning_sequences",
        "1-1,2,3,66.67,1",
        "1-2,2,2,100.00,2",
    ]


def test_refresh_during_a_worker_write_does_not_lose_the_partial_life(tmp_path: Path) -> None:
    from mario_rl.core.level_rates import DistributedRates

    log = tmp_path / "attempts_0.csv"
    raw = (Path(__file__).parents[1] / "fixtures" / "attempts-restore.csv").read_bytes()
    cut = raw.index(b"False") + 2
    log.write_bytes(raw[:cut])
    totals = DistributedRates(tmp_path)
    totals.refresh()
    assert not totals.rates.attempts
    with log.open("ab") as stream:
        stream.write(raw[cut:])
    totals.refresh()
    assert totals.rates.attempts.total() == 7
