"""A cumulative flag from one level used to count again on every later level."""

from pathlib import Path

import pandas as pd
import pytest

from mario_rl.dashboard.aggregators import aggregate_level_stats
from mario_rl.dashboard.aggregators import aggregate_level_stats_direct
from mario_rl.dashboard.aggregators import aggregate_rate_data
from mario_rl.dashboard.aggregators import aggregate_rate_data_direct
from mario_rl.dashboard.aggregators import aggregate_death_hotspots_direct
from mario_rl.dashboard.aggregators import aggregate_timeout_hotspots_direct
from mario_rl.dashboard.aggregators import aggregate_death_distribution_direct
from mario_rl.dashboard.aggregators import aggregate_action_distribution
from mario_rl.dashboard.aggregators import aggregate_action_distribution_direct
from mario_rl.core.level_rates import Attempt
from mario_rl.core.level_rates import AttemptLog


@pytest.mark.parametrize("from_disk", [False, True])
def test_switching_levels_credited_the_next_level_with_the_previous_win(tmp_path: Path, from_disk: bool) -> None:
    rows = pd.DataFrame(
        {
            "current_level": ["1-1", "1-2", "1-1", "1-1", "1-2"],
            "steps": [100, 160, 230, 240, 280],
            "episodes": [1, 2, 3, 3, 4],
            "flags": [1, 1, 2, 2, 2],
            "deaths": [0, 1, 1, 1, 2],
            "reward": [493, -6, 482, 482, -7],
        }
    )
    if from_disk:
        rows.to_csv(tmp_path / "worker_0.csv", index=False)
        stats = aggregate_level_stats_direct(str(tmp_path))
        rates = aggregate_rate_data_direct(str(tmp_path), 200)
    else:
        stats = aggregate_level_stats({0: rows})
        rates = aggregate_rate_data({0: rows}, 200)
    assert (stats["1-2"].flags, stats["1-2"].episodes) == (0, 2)
    assert (stats["1-1"].flags, stats["1-1"].episodes, stats["1-1"].deaths) == (2, 2, 0)
    assert [point.completion_rate for point in rates["1-2"]] == [0, 0]
    assert [point.completion_rate for point in rates["1-1"]] == [100, 100]


def test_last_x_on_a_real_8_1_clear_was_clipped_to_zero() -> None:
    rows = pd.DataFrame([{"world": 8, "stage": 1, "x_pos": 6009, "reward": 493, "flags": 1}])
    assert aggregate_level_stats({0: rows})["8-1"].best_x == 6009


def test_restored_win_and_rollout_summary_cannot_inflate_fresh_start_rates(tmp_path: Path) -> None:
    pd.DataFrame([{"world": 1, "stage": 1, "flags": 2, "reward": 493}]).to_csv(tmp_path / "worker_0.csv", index=False)
    log = AttemptLog(tmp_path)
    log.record(52, Attempt(1, 2, 0, 1, 0, 305, 8.0, -6.0, False))
    log.record(450, Attempt(1, 2, 1, 0, 0, 3161, 24.0, 490.0, True))
    log.flush()
    other = AttemptLog(tmp_path, 1)
    other.record(524, Attempt(1, 2, 1, 0, 0, 3161, 24.0, 490.0, False))
    other.flush()
    stats = aggregate_level_stats_direct(str(tmp_path))
    assert set(stats) == {"1-2"}
    assert (stats["1-2"].episodes, stats["1-2"].flags, stats["1-2"].deaths) == (2, 1, 1)
    (point,) = aggregate_rate_data_direct(str(tmp_path))["1-2"]
    assert point.completion_rate == 50


def test_new_eight_button_policy_disappeared_from_the_action_chart(tmp_path: Path) -> None:
    rows = pd.DataFrame([{"world": 8, "stage": 4, "steps": 400, "action_dist": "5,2,7,30,40,4,0,12"}])
    rows.to_csv(tmp_path / "worker_1.csv", index=False)
    assert aggregate_action_distribution_direct(str(tmp_path))["8-4"][0].percentages[-1] == 12
    assert aggregate_action_distribution({1: rows})["8-4"][0].percentages[-1] == 12


def test_old_distributed_flushes_with_many_endings_cannot_be_attributed_to_the_last_level() -> None:
    rows = pd.DataFrame(
        [
            {"world": 4, "stage": 1, "steps": 128, "episodes": 2, "flags": 0, "snapshot_restores": 0},
            {"world": 8, "stage": 1, "steps": 448, "episodes": 5, "flags": 0, "snapshot_restores": 0},
        ]
    )
    assert not aggregate_level_stats({0: rows})["8-1"].attributable
    assert aggregate_rate_data({0: rows}) == {}


def test_deaths_on_5_4_were_attributed_to_8_3_when_the_worker_reset_mid_batch(tmp_path: Path) -> None:
    # One real 3,509-step worker trace, including 22 retries.
    path = Path(__file__).parents[1] / "fixtures" / "attempts-restore.csv"
    (tmp_path / "attempts_0.csv").write_bytes(path.read_bytes())
    stats = aggregate_level_stats_direct(str(tmp_path))
    assert sum(row.episodes for row in stats.values()) == 7
    assert stats["5-4"].episodes == 2
    assert aggregate_death_hotspots_direct(str(tmp_path))["5-4"][275] == 6
    assert aggregate_timeout_hotspots_direct(str(tmp_path))["1-1"] == {875: 3, 900: 1, 950: 1}
    points = aggregate_death_distribution_direct(str(tmp_path), 1000, 25)["5-4"]
    assert [(p.steps, p.position_counts[275]) for p in points] == [(2000, 5), (3000, 1)]


def test_grouped_worker_positions_dropped_deaths_from_the_second_level(tmp_path: Path) -> None:
    rows = pd.DataFrame([{"steps": 64, "death_positions": "5-4:279,296|8-3:433,833", "timeout_positions": "1-1:875"}])
    rows.to_csv(tmp_path / "worker_0.csv", index=False)
    assert aggregate_death_hotspots_direct(str(tmp_path)) == {"5-4": {275: 2}, "8-3": {425: 1, 825: 1}}
    assert aggregate_timeout_hotspots_direct(str(tmp_path)) == {"1-1": {875: 1}}


def test_loaded_trajectories_counted_22_restores_as_fresh_attempts() -> None:
    rows = pd.read_csv(Path(__file__).parents[1] / "fixtures" / "attempts-restore.csv")
    stats = aggregate_level_stats({0: rows})
    rates = aggregate_rate_data({0: rows})
    assert sum(row.episodes for row in stats.values()) == 7
    assert sum(row.episodes for group in rates.values() for row in group) == 7


@pytest.mark.parametrize("cut", [2, 14, 30, -3])
def test_dashboard_mid_flush_keeps_complete_lives_until_the_last_row_is_written(tmp_path: Path, cut: int) -> None:
    raw = (Path(__file__).parents[1] / "fixtures" / "attempts-restore.csv").read_bytes()
    path = tmp_path / "attempts_0.csv"
    start = raw.rindex(b"\n", 0, raw.rindex(b"False")) + 1
    end = raw.rindex(b"False") + 5
    path.write_bytes(raw[:start] + raw[start:end][:cut])
    assert sum(row.episodes for row in aggregate_level_stats_direct(str(tmp_path)).values()) == 6
    path.write_bytes(raw)
    assert sum(row.episodes for row in aggregate_level_stats_direct(str(tmp_path)).values()) == 7
