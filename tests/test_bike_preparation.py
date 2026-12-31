"""Regression checks for the serial bottleneck and global target weighting across workers."""

import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from excitebike.game import rom_path
from excitebike.riding import episode
from excitebike.stream import Pipeline
from excitebike.targets import samples
from mario_rl.runtime import Run


@pytest.mark.skipif(
    not os.getenv("EXCITEBIKE_DATA") or not os.getenv("EXCITEBIKE_ROM"), reason="requires recorded wins and losses"
)
def test_target_preparation_uses_workers_without_reweighting_losing_races(tmp_path: Path) -> None:
    demos = Path(os.environ["EXCITEBIKE_DATA"]) / "demos"
    paths = [demos / f"{name}.npz" for name in ("B5-20-final", "A1-0-challenge", "B5-20-challenge", "B1-0-final")]
    expected = samples(paths, "cpu", course=True, recovery=True)
    assert expected.counts["firsts"] < len(paths)
    assert len(expected.alternatives) and len(expected.standard)
    run = Run(tmp_path, 4, rom_path)
    try:
        actual = samples(paths, "cpu", course=True, recovery=True, run=run)
        assert run.cpu.value > 0
        assert actual.counts == expected.counts
        for field in fields(expected):
            if field.name != "counts":
                torch.testing.assert_close(getattr(actual, field.name), getattr(expected, field.name), rtol=0, atol=0)
        with pytest.raises(ValueError, match="No first-place"):
            samples(paths[:1], "cpu", run=run)
    finally:
        run.close()


@pytest.fixture
def small_pool(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    capacity = 64 * 1024
    statvfs = os.statvfs

    def limited(path: str) -> object:
        return SimpleNamespace(f_bavail=capacity // 4096, f_frsize=4096) if path == "/dev/shm" else statvfs(path)

    def transfer(fn: Callable, jobs: Iterable[tuple]) -> list:
        parts = [fn(*job) for job in jobs]
        size = sum(
            t.nbytes
            for part in parts
            if part is not None
            for f in fields(part)
            if isinstance(t := getattr(part, f.name), torch.Tensor)
        )
        assert size <= capacity
        return parts

    monkeypatch.setattr(os, "statvfs", limited)
    return SimpleNamespace(workers=2, map=transfer, elapsed=0.0)


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires recorded wins and losses")
def test_tiny_shared_memory_does_not_drop_races_or_overflow_worker_transfers(small_pool: Run) -> None:
    demos = Path(os.environ["EXCITEBIKE_DATA"]) / "demos"
    paths = [demos / f"B5-20-{leg}.npz" for leg in ("challenge", "final")]
    expected = samples(paths, "cpu", recovery=True)
    actual = samples(paths, "cpu", recovery=True, run=small_pool)
    assert actual.counts == expected.counts
    assert torch.equal(actual.branches, expected.branches)
    assert torch.equal(actual.weights, expected.weights)


@pytest.mark.parametrize("target", ["bike", "bike-recovery", "bike-selfplay"])
def test_training_avoids_huge_page_stalls_and_allows_overrides(target: str) -> None:
    key = "NUMPY_MADVISE_HUGEPAGE"
    probe = shlex.join([sys.executable, "-c", f"import os; print(os.getenv('{key}'))"])
    cmd = ["make", "-s", "-o", "native", target, f"PYTHON={probe}"]
    root = Path(__file__).resolve().parents[1]
    env = {"PATH": os.environ["PATH"]}
    assert subprocess.check_output(cmd, cwd=root, env=env, text=True).strip() == "0"
    assert subprocess.check_output(cmd, cwd=root, env=env | {key: "1"}, text=True).strip() == "1"


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires a race with matching search traces")
def test_stream_exceeded_shared_memory_even_when_whole_round_fell_back_to_local_targets(
    tmp_path: Path, small_pool: Run
) -> None:
    for directory in ("branches", "demos"):
        (tmp_path / directory).mkdir()
    actor = Path(os.environ["EXCITEBIKE_ACTOR"])
    rows = episode(actor, tmp_path, 0, "A", 1, 0, 10001)
    assert len(rows) == 2
    stream = Pipeline(small_pool, tmp_path, sum(row["frames"] for row in rows), 1)
    stream.ready.put(rows)
    stream.ready.put(None)
    (block,) = stream._blocks("cpu")
    assert len(block.data.branches) == sum(row["decisions"] for row in rows)
