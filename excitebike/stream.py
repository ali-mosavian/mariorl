"""Train on verified groups of completed episodes while workers keep the round's original policy."""

from __future__ import annotations

import json
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from queue import SimpleQueue

from mario_rl.runtime import Run
from mario_rl.runtime import write_json

from .audit import check_targets
from .audit import inspect
from .audit import reconcile
from .collect import totals
from .improve import Block
from .improve import improve_blocks
from .starts import select
from .targets import Partition
from .targets import Samples
from .targets import merge_partitions
from .targets import partitions
from .targets import read_partition

type Episode = list[dict]


def group(episodes: Iterable[Episode], size: int, budget: int) -> Iterator[list[Episode]]:
    # Keep one winner for the last group, which can consist entirely of truncated races.
    reserve = None
    pending = []
    used = won = 0
    for episode in episodes:
        frames = sum(row["frames"] for row in episode)
        budget -= frames
        if reserve is None and any(row["first"] for row in episode):
            reserve = episode
            continue
        pending.append(episode)
        used += frames
        won += sum(row["first"] for row in episode)
        if len(pending) >= size and won and budget >= used // 4:
            yield pending
            pending = []
            used = won = 0
    if budget or reserve is None:
        raise ValueError("Incomplete collection or no first-place demonstrations")
    yield [*pending, reserve]


def _prepare(folder: Path, rows: list[dict]) -> Partition:
    for row in rows:
        if inspect(folder, row) != row["value_changes"]:
            raise ValueError(f"Unverified search data for {row['file']}")
    return read_partition([folder / "demos" / row["file"] for row in rows], recovery=True, course=True)


class Pipeline:
    def __init__(self, run: Run, folder: Path, frames: int, size: int) -> None:
        self.run = run
        self.folder = folder
        self.frames = frames
        self.size = size
        self.ready: SimpleQueue[Episode | None] = SimpleQueue()
        self.seen: set[int] = set()
        self.timings: list[dict] = []

    def replay(self) -> None:
        order = self.folder / "order.json"
        if not order.is_file():
            raise ValueError("Cannot replay a streamed update without its episode order")
        keys = json.loads(order.read_text())
        episodes: dict[int, Episode] = {}
        for row in json.loads((self.folder / "races.json").read_text()):
            episodes.setdefault(row["index"], []).append(row)
        if sorted(keys) != sorted(episodes):
            raise ValueError("Invalid training episode order")
        for key in keys:
            self.ready.put(episodes[key])

    def _load(self) -> Iterator[tuple[list[Episode], list[Partition], dict]]:
        for episodes in group(iter(self.ready.get, None), self.size, self.frames):
            timing = {"prepare": self.run.elapsed}
            rows = sorted((row for episode in episodes for row in episode), key=lambda r: r["file"])
            parts = partitions(rows, partial(_prepare, self.folder), self.run)
            timing["ready"] = self.run.elapsed
            yield episodes, parts, timing

    def _blocks(self, device: str) -> Iterator[Block]:
        # Prefetch one block on the existing CPU pool. Only the learner touches CUDA during graph capture.
        batches = self._load()
        with ThreadPoolExecutor(1) as prefetch:
            pending = prefetch.submit(next, batches, None)
            while item := pending.result():
                pending = prefetch.submit(next, batches, None)
                episodes, parts, timing = item
                timing["transfer"] = self.run.elapsed
                keys = tuple(episode[0]["index"] for episode in episodes)
                if self.seen.intersection(keys) or len(set(keys)) != len(keys):
                    raise ValueError("Repeated training episode")
                self.seen.update(keys)
                rows = [row for episode in episodes for row in episode]
                counts = totals(rows)
                data = merge_partitions(parts, device, len(rows))
                check_targets(data.counts, counts)
                timing.update(frames=counts["frames"], train=self.run.elapsed)
                yield Block(data, counts["frames"], keys)
                timing["finish"] = self.run.elapsed
                self.timings.append(timing)

    def update(self, collect: Callable[[], None], actor: Path, source: Path, original: Samples, seed: int) -> dict:
        def produce() -> None:
            try:
                collect()
            finally:
                self.ready.put(None)

        with ThreadPoolExecutor(1) as worker:
            task = worker.submit(produce)
            try:
                result = improve_blocks(
                    actor,
                    self.folder,
                    original,
                    self._blocks(original.x.device.type),
                    self.frames,
                    seed,
                    lambda: select(source, self.folder, actor, original.x.device),
                )
            finally:
                task.result()
        rows = json.loads((self.folder / "races.json").read_text())
        if self.seen != {r["index"] for r in rows}:
            raise RuntimeError("Training did not cover the collected episodes")
        counts = reconcile(self.folder, rows)
        if result["branch_inputs"] != counts["decisions"] * result["passes"]:
            raise RuntimeError("Incomplete training coverage")
        stats = dict(**result, collection=counts)
        write_json(self.folder / "pipeline.json", self.timings)
        write_json(self.folder / "training.json", stats)
        return stats
