"""One worker pool and one count of actual FCEUmm frames, including replay and warmup."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mario_single_env as native
import numpy as np
import torch

from .game import rom_path
from .throughput import Monitor

MILESTONE = 10_000_000


def cores() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def initialize(raw: Any, cpu: Any) -> None:
    global _cpu
    _cpu = cpu
    torch.set_num_threads(1)
    native.measure(np.frombuffer(raw, np.uint64))


def invoke[T](fn: Callable[..., T], args: tuple) -> T:
    before = time.process_time_ns()
    try:
        return fn(*args)
    finally:
        with _cpu.get_lock():
            _cpu.value += time.process_time_ns() - before


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Run:
    def __init__(
        self, out: Path, workers: int, validate_rom: Callable[[], str] = rom_path, *, monitor: bool = False
    ) -> None:
        validate_rom()
        self.start = time.monotonic_ns()
        self.out = out
        self.workers = workers
        mp.set_forkserver_preload(["mario_rl.policy"])
        ctx = mp.get_context("forkserver")
        self.raw = ctx.RawArray("Q", 4)
        self.meter = np.frombuffer(self.raw, np.uint64)
        self.meter[2] = MILESTONE
        self.cpu = ctx.Value("Q", 0)
        initialize(self.raw, self.cpu)
        self.pool = ProcessPoolExecutor(workers, mp_context=ctx, initializer=initialize, initargs=(self.raw, self.cpu))
        self.stages = []
        self.milestones = {}
        self.monitor = Monitor(out / "throughput.csv", self.meter, self.start) if monitor else None

    @property
    def elapsed(self) -> float:
        return (time.monotonic_ns() - self.start) / 1e9

    @property
    def total_cpu(self) -> float:
        return (time.process_time_ns() + self.cpu.value) / 1e9

    def submit[T](self, fn: Callable[..., T], *args: Any) -> Future[T]:
        return self.pool.submit(invoke, fn, args)

    def map[T](self, fn: Callable[..., T], args: Iterable[tuple]) -> list[T]:
        tasks = [self.submit(fn, *params) for params in args]
        return [f.result() for f in tasks]

    def log(self) -> None:
        if self.meter[3]:
            self.milestones["ten_million_frames"] = (int(self.meter[3]) - self.start) / 1e9
        write_json(
            self.out / "timing.json",
            dict(
                workers=self.workers,
                wall_seconds=self.elapsed,
                frames=int(self.meter[0]),
                rendered=int(self.meter[1]),
                milestones_seconds=self.milestones,
                stages=self.stages,
            ),
        )

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        wall = self.elapsed
        cpu = self.total_cpu
        frames, rendered = map(int, self.meter[:2])
        print(f"{name} starting at {wall:.1f}s", flush=True)
        yield
        seconds = self.elapsed - wall
        delta = int(self.meter[0]) - frames
        self.stages.append(
            dict(
                name=name,
                wall_seconds=seconds,
                cpu_seconds=self.total_cpu - cpu,
                frames=delta,
                rendered=int(self.meter[1]) - rendered,
                elapsed_seconds=self.elapsed,
            )
        )
        self.log()
        print(f"{name} {delta:,} local emulator frames in {seconds:.2f}s, {self.elapsed:.2f}s total", flush=True)

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)
        if self.monitor is not None:
            self.monitor.close()
        self.log()
        native.measure(np.zeros(4, np.uint64))
