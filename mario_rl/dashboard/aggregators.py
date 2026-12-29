"""Data aggregation functions for the training dashboard using DuckDB.

Queries CSV + Parquet files directly via DuckDB for optimal performance.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd

from mario_rl.core.level_rates import ATTEMPT_FIELDS
from mario_rl.dashboard.query import get_metrics_dir
from mario_rl.dashboard.query import query_workers

# Verified 8-1 clears end at x=6009, on page 23.
MAX_VALID_X_POS = 24 * 256 - 1


@dataclass
class LevelStats:
    """Aggregated statistics for a single level."""

    level: str
    episodes: int = 0
    deaths: int = 0
    flags: int = 0
    best_x: int = 0
    avg_reward: float = 0.0
    min_reward: float = 0.0
    max_reward: float = 0.0
    avg_speed: float = 0.0
    min_speed: float = 0.0
    max_speed: float = 0.0
    attributable: bool = True


@dataclass
class ActionDistPoint:
    """Action distribution at a single time point."""

    steps: int
    percentages: list[float]


@dataclass
class RatePoint:
    """Death/completion/timeout rate at a single time point."""

    steps: int
    deaths: int
    flags: int
    episodes: int
    timeouts: int = 0

    @property
    def deaths_per_episode(self) -> float:
        return self.deaths / self.episodes if self.episodes > 0 else 0

    @property
    def timeouts_per_episode(self) -> float:
        return self.timeouts / self.episodes if self.episodes > 0 else 0

    @property
    def completion_rate(self) -> float:
        return (self.flags / self.episodes * 100) if self.episodes > 0 else 0


@dataclass
class DeathDistPoint:
    """Death distribution by position at a single time point."""

    steps: int
    position_counts: dict[int, int]  # bucket -> count


@dataclass
class XPosProgressPoint:
    """X position progress at a single time point."""

    steps: int
    avg_x_pos: float
    max_x_pos: int
    episode_count: int


def level_sort_key(level: str) -> tuple[int, int]:
    """Sort key for level names like '1-1', '2-3', etc."""
    try:
        parts = level.split("-")
        return (int(parts[0]), int(parts[1]))
    except (ValueError, IndexError):
        return (999, 999)


def _get_level_expr(columns: list[str]) -> str:
    """Get SQL expression for level based on available columns."""
    if "current_level" in columns:
        if "world" in columns and "stage" in columns:
            return "COALESCE(current_level, CAST(world AS VARCHAR) || '-' || CAST(stage AS VARCHAR))"
        return "current_level"
    elif "world" in columns and "stage" in columns:
        return "CAST(world AS VARCHAR) || '-' || CAST(stage AS VARCHAR)"
    return "'1-1'"  # Default level if no level info


def _on_disk(directory: str) -> duckdb.DuckDBPyRelation:
    root = Path(directory)
    if any(root.glob("attempts_*.csv")):
        # A concurrent flush may end partway through a number or the final boolean.
        rows = duckdb.read_csv(
            str(root / "attempts_*.csv"),
            header=True,
            auto_detect=False,
            delimiter=",",
            columns=dict.fromkeys(ATTEMPT_FIELDS, "VARCHAR"),
            null_padding=True,
        )
        # DuckDB can evaluate casts before filtering out an incomplete record.
        types = {"speed": "DOUBLE", "reward": "DOUBLE", "restored": "BOOLEAN"}
        projection = ", ".join(f"TRY_CAST({k} AS {types.get(k, 'BIGINT')}) AS {k}" for k in ATTEMPT_FIELDS)
        return rows.filter("restored IN ('True', 'False')").project(projection)
    return query_workers(directory, "SELECT * FROM workers")


def _in_memory(workers: dict[int, pd.DataFrame]) -> duckdb.DuckDBPyRelation | None:
    parts = [df.assign(worker_id=wid) for wid, df in workers.items() if not df.empty]
    return duckdb.from_df(pd.concat(parts, ignore_index=True)) if parts else None


def _attempts(source: duckdb.DuckDBPyRelation) -> duckdb.DuckDBPyRelation:
    cols = source.columns
    if "restored" in cols:
        source = source.filter("NOT restored")
    level = _get_level_expr(cols)
    # Old distributed logs combined several endings with a snapshot of the worker's next level.
    attributable = "snapshot_restores" not in cols
    order = ", ".join(k for k in ("timestamp", "steps", "episodes") if k in cols)
    x = ", ".join(k for k in ("x_pos", "best_x") if k in cols)

    def column(name: str) -> str:
        return f"COALESCE({name}, 0)" if name in cols else "0"

    def count(name: str) -> str:
        if not attributable:
            return "0"
        if "episodes" not in cols:
            return "1" if name == "episodes" else column(name)
        if name not in cols:
            return "0"
        # Difference each worker's counters BEFORE grouping by level or time bucket.
        value = f"CAST({column(name)} AS BIGINT)"
        prior = f"LAG({value}, 1, 0) OVER (PARTITION BY worker_id ORDER BY {order})"
        return f"CASE WHEN {value} < {prior} THEN {value} ELSE {value} - {prior} END"

    return source.project(f"""
        {level} AS level, {column("steps")} AS steps,
        {count("episodes")} AS episodes, {count("flags")} AS flags,
        {count("deaths")} AS deaths, {count("timeouts")} AS timeouts,
        {f"COALESCE({x}, 0)" if x else "0"} AS x,
        {column("reward")} AS reward, {column("speed")} AS speed,
        {attributable} AS attributable
    """).filter("level IS NOT NULL AND level <> '?' AND (episodes > 0 OR NOT attributable)")


def _level_stats(source: duckdb.DuckDBPyRelation) -> dict[str, LevelStats]:
    rows = (
        _attempts(source)
        .aggregate(
            f"""
        level, SUM(episodes), SUM(deaths), SUM(flags),
        MAX(CASE WHEN x BETWEEN 0 AND {MAX_VALID_X_POS} THEN x ELSE 0 END),
        AVG(reward), MIN(reward), MAX(reward), AVG(speed), MIN(speed), MAX(speed), BOOL_AND(attributable)
    """,
            "level",
        )
        .order("level")
    )
    return {row[0]: LevelStats(*row) for row in rows.fetchall()}


def _rates(source: duckdb.DuckDBPyRelation, bucket: int) -> dict[str, list[RatePoint]]:
    if bucket <= 0:
        raise ValueError("Bucket size must be positive")
    rows = (
        _attempts(source)
        .filter("attributable")
        .project(f"*, (steps // {bucket}) * {bucket} AS bucket")
        .aggregate("level, bucket, SUM(deaths), SUM(flags), SUM(episodes), SUM(timeouts)", "level, bucket")
        .order("level, bucket")
    )
    rates: dict[str, list[RatePoint]] = {}
    for level, *values in rows.fetchall():
        rates.setdefault(level, []).append(RatePoint(*values))
    return rates


def aggregate_level_stats_direct(checkpoint_dir: str) -> dict[str, LevelStats]:
    return _level_stats(_on_disk(checkpoint_dir))


def aggregate_action_distribution_direct(
    checkpoint_dir: str,
    max_points_per_level: int = 100,
) -> dict[str, list[ActionDistPoint]]:
    """Aggregate action distribution data per level directly from files."""
    try:
        columns = query_workers(checkpoint_dir, "SELECT * FROM workers LIMIT 0").columns
    except Exception:
        return {}

    if "action_dist" not in columns:
        return {}

    level_expr = _get_level_expr(columns)

    try:
        result = query_workers(
            checkpoint_dir,
            f"""
            WITH ranked AS (
                SELECT
                    {level_expr} AS level,
                    steps,
                    action_dist,
                    NTILE({max_points_per_level}) OVER (PARTITION BY {level_expr} ORDER BY steps) as bucket
                FROM workers
                WHERE action_dist IS NOT NULL
                  AND action_dist != ''
                  AND {level_expr} IS NOT NULL
                  AND {level_expr} != '?'
            ),
            first_per_bucket AS (
                SELECT level, steps, action_dist, bucket,
                    ROW_NUMBER() OVER (PARTITION BY level, bucket ORDER BY steps) as bucket_rn
                FROM ranked
            )
            SELECT level, steps, action_dist
            FROM first_per_bucket
            WHERE bucket_rn = 1
            ORDER BY level, steps
        """,
        ).df()
    except Exception:
        return {}

    # Use zip over numpy arrays instead of iterrows()
    action_data: dict[str, list[ActionDistPoint]] = {}
    levels = result["level"].values
    steps_arr = result["steps"].values
    dists = result["action_dist"].values

    for level, steps, dist_str in zip(levels, steps_arr, dists, strict=False):
        level = str(level)
        if dist_str and isinstance(dist_str, str):
            try:
                pcts = [float(p) for p in dist_str.split(",")]
                if len(pcts) in (7, 8, 12):
                    if level not in action_data:
                        action_data[level] = []
                    action_data[level].append(ActionDistPoint(steps=int(steps), percentages=pcts))
            except (ValueError, TypeError):
                pass

    return action_data


def aggregate_rate_data_direct(checkpoint_dir: str, step_bucket_size: int = 10000) -> dict[str, list[RatePoint]]:
    return _rates(_on_disk(checkpoint_dir), step_bucket_size)


def _positions(source: duckdb.DuckDBPyRelation | None, kind: str) -> duckdb.DuckDBPyRelation | None:
    if source is None:
        return None
    cols = source.columns
    if "restored" in cols:
        # Count every life for practice hotspots, including snapshot retries.
        positions = source.filter(f"{kind}s > 0").project(f"{_get_level_expr(cols)} AS level, steps, x_pos AS pos")
    elif f"{kind}_positions" in cols:
        steps = "steps" if "steps" in cols else "0"
        positions = (
            source.project(f"{steps} AS steps, UNNEST(string_split(CAST({kind}_positions AS VARCHAR), '|')) AS entry")
            .filter("entry LIKE '%:%'")
            .project(
                "steps, split_part(entry, ':', 1) AS level, "
                "TRY_CAST(TRIM(UNNEST(string_split(split_part(entry, ':', 2), ','))) AS INTEGER) AS pos"
            )
        )
    else:
        return None
    return positions.filter(f"pos BETWEEN 1 AND {MAX_VALID_X_POS}")


def _hotspots(source: duckdb.DuckDBPyRelation | None, kind: str) -> dict[str, dict[int, int]]:
    positions = _positions(source, kind)
    if positions is None:
        return {}
    rows = positions.project("level, (pos // 25) * 25 AS bucket").aggregate("level, bucket, COUNT(*)", "level, bucket")
    hotspots: dict[str, dict[int, int]] = {}
    for level, bucket, count in rows.fetchall():
        hotspots.setdefault(level, {})[bucket] = count
    return hotspots


def aggregate_death_hotspots_direct(checkpoint_dir: str) -> dict[str, dict[int, int]]:
    return _hotspots(_on_disk(checkpoint_dir), "death")


def aggregate_timeout_hotspots_direct(checkpoint_dir: str) -> dict[str, dict[int, int]]:
    return _hotspots(_on_disk(checkpoint_dir), "timeout")


def load_difficulty_ranges(checkpoint_dir: str) -> dict[str, list[tuple[int, int]]]:
    """Load difficulty ranges from difficulty_ranges.json.

    Returns:
        Dict mapping level_id -> list of (start_x, end_x) tuples.
    """
    import json

    ranges_path = Path(checkpoint_dir) / "difficulty_ranges.json"
    if not ranges_path.exists():
        # Try metrics subdirectory
        ranges_path = get_metrics_dir(checkpoint_dir) / "difficulty_ranges.json"

    if not ranges_path.exists():
        return {}

    try:
        with open(ranges_path) as f:
            data = json.load(f)
        # Convert [[start, end], ...] to [(start, end), ...]
        return {level: [(r[0], r[1]) for r in ranges] for level, ranges in data.items()}
    except Exception:
        return {}


def aggregate_xpos_progress_direct(
    checkpoint_dir: str,
    step_bucket_size: int = 10000,
) -> dict[str, list[XPosProgressPoint]]:
    """Aggregate X position progress over time per level directly from files.

    Args:
        checkpoint_dir: Path to checkpoint directory.
        step_bucket_size: Size of time buckets in steps.

    Returns:
        Dict mapping level to list of XPosProgressPoint (sorted by steps).
    """
    try:
        columns = query_workers(checkpoint_dir, "SELECT * FROM workers LIMIT 0").columns
    except Exception:
        return {}

    # Need x_pos column
    x_pos_cols = [c for c in ["x_pos", "best_x"] if c in columns]
    if not x_pos_cols:
        return {}

    level_expr = _get_level_expr(columns)
    x_pos_expr = f"COALESCE({x_pos_cols[0]}, 0)"

    try:
        result = query_workers(
            checkpoint_dir,
            f"""
            SELECT
                {level_expr} AS level,
                (steps // {step_bucket_size}) * {step_bucket_size} AS step_bucket,
                AVG({x_pos_expr}) AS avg_x_pos,
                MAX({x_pos_expr}) AS max_x_pos,
                COUNT(*) AS episode_count
            FROM workers
            WHERE {level_expr} IS NOT NULL
              AND {level_expr} != '?'
              AND {x_pos_expr} > 0
              AND {x_pos_expr} <= {MAX_VALID_X_POS}
            GROUP BY level, step_bucket
            ORDER BY level, step_bucket
        """,
        ).df()
    except Exception:
        return {}

    xpos_data: dict[str, list[XPosProgressPoint]] = {}
    levels = result["level"].values
    buckets = result["step_bucket"].values
    avg_x = result["avg_x_pos"].values
    max_x = result["max_x_pos"].values
    counts = result["episode_count"].values

    for level, bucket, avg, mx, cnt in zip(levels, buckets, avg_x, max_x, counts, strict=False):
        level = str(level)
        if level not in xpos_data:
            xpos_data[level] = []
        xpos_data[level].append(
            XPosProgressPoint(
                steps=int(bucket),
                avg_x_pos=float(avg),
                max_x_pos=int(mx),
                episode_count=int(cnt),
            )
        )

    return xpos_data


def _death_distribution(
    source: duckdb.DuckDBPyRelation | None, step_bucket_size: int, pos_bucket_size: int
) -> dict[str, list[DeathDistPoint]]:
    if step_bucket_size <= 0 or pos_bucket_size <= 0:
        raise ValueError("Bucket size must be positive")
    positions = _positions(source, "death")
    if positions is None:
        return {}
    rows = (
        positions.project(
            f"level, (steps // {step_bucket_size}) * {step_bucket_size} AS step_bucket, "
            f"(pos // {pos_bucket_size}) * {pos_bucket_size} AS pos_bucket"
        )
        .aggregate("level, step_bucket, pos_bucket, COUNT(*)", "level, step_bucket, pos_bucket")
        .order("level, step_bucket, pos_bucket")
    )
    result: dict[str, list[DeathDistPoint]] = {}
    for level, steps, pos, count in rows.fetchall():
        points = result.setdefault(level, [])
        if not points or points[-1].steps != steps:
            points.append(DeathDistPoint(steps=steps, position_counts={}))
        points[-1].position_counts[pos] = count
    return result


def aggregate_death_distribution_direct(
    checkpoint_dir: str, step_bucket_size: int = 50000, pos_bucket_size: int = 100
) -> dict[str, list[DeathDistPoint]]:
    return _death_distribution(_on_disk(checkpoint_dir), step_bucket_size, pos_bucket_size)


def aggregate_death_distribution(
    workers: dict[int, pd.DataFrame], step_bucket_size: int = 50000, pos_bucket_size: int = 100
) -> dict[str, list[DeathDistPoint]]:
    return _death_distribution(_in_memory(workers), step_bucket_size, pos_bucket_size)


def sample_data(data: list, max_points: int = 30) -> list:
    """Sample data points evenly for visualization."""
    if len(data) <= max_points:
        return data

    indices = [int(i * len(data) / max_points) for i in range(max_points)]
    return [data[i] for i in indices]


# =============================================================================
# Legacy functions that work on DataFrames (for compatibility with tabs)
# =============================================================================


def aggregate_level_stats(workers: dict[int, pd.DataFrame]) -> dict[str, LevelStats]:
    source = _in_memory(workers)
    return _level_stats(source) if source is not None else {}


def aggregate_action_distribution(
    workers: dict[int, pd.DataFrame],
    max_points_per_level: int = 100,
) -> dict[str, list[ActionDistPoint]]:
    """Aggregate action distribution data per level using DuckDB."""
    if not workers:
        return {}

    all_dfs = [df.assign(worker_id=wid) for wid, df in workers.items() if len(df) > 0]
    if not all_dfs:
        return {}

    combined = pd.concat(all_dfs, ignore_index=True)
    columns = list(combined.columns)

    if "action_dist" not in columns:
        return {}

    level_expr = _get_level_expr(columns)

    result = duckdb.sql(f"""
        WITH ranked AS (
            SELECT
                {level_expr} AS level,
                steps,
                action_dist,
                NTILE({max_points_per_level}) OVER (PARTITION BY {level_expr} ORDER BY steps) as bucket
            FROM combined
            WHERE action_dist IS NOT NULL
              AND action_dist != ''
              AND {level_expr} IS NOT NULL
              AND {level_expr} != '?'
        ),
        first_per_bucket AS (
            SELECT level, steps, action_dist, bucket,
                ROW_NUMBER() OVER (PARTITION BY level, bucket ORDER BY steps) as bucket_rn
            FROM ranked
        )
        SELECT level, steps, action_dist
        FROM first_per_bucket
        WHERE bucket_rn = 1
        ORDER BY level, steps
    """).df()

    action_data: dict[str, list[ActionDistPoint]] = {}
    levels = result["level"].values
    steps_arr = result["steps"].values
    dists = result["action_dist"].values

    for level, steps, dist_str in zip(levels, steps_arr, dists, strict=False):
        level = str(level)
        if dist_str and isinstance(dist_str, str):
            try:
                pcts = [float(p) for p in dist_str.split(",")]
                if len(pcts) in (7, 8, 12):
                    if level not in action_data:
                        action_data[level] = []
                    action_data[level].append(ActionDistPoint(steps=int(steps), percentages=pcts))
            except (ValueError, TypeError):
                pass

    return action_data


def aggregate_rate_data(workers: dict[int, pd.DataFrame], step_bucket_size: int = 10000) -> dict[str, list[RatePoint]]:
    source = _in_memory(workers)
    return _rates(source, step_bucket_size) if source is not None else {}


def aggregate_death_hotspots_from_csv(
    workers: dict[int, pd.DataFrame],
) -> dict[str, dict[int, int]]:
    return _hotspots(_in_memory(workers), "death")
