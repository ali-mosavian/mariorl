"""Collect verified race files from any number of self-play hosts."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event

from mario_rl.rates import collection_rates
from mario_rl.rates import format_rates
from mario_rl.runtime import write_json

from .collect import prepare
from .collect import totals
from .game import LIMIT
from .leases import Dispatch
from .leases import Queue
from .riding import FULL_SEARCH
from .riding import Lookahead
from .riding import legs

PARTS = ("demos", "branches")


class Round:
    def __init__(
        self,
        model: Path,
        folder: Path,
        budget: int,
        seed: int,
        rehearse: bool = False,
        *,
        last: bool = True,
        plan: Lookahead = FULL_SEARCH,
        pipeline: int = 0,
        on_episode: Callable[[list[dict]], None] | None = None,
    ) -> None:
        self.folder = folder
        self.last = last
        self.collected = Event()
        self.drained = Event()
        self.plan = plan
        self.on_episode = on_episode
        self.dispatch = Dispatch(budget)
        self.config = prepare(model, folder, budget, seed, rehearse, plan, pipeline)
        if (folder / "collected.json").exists() or any(any((folder / part).iterdir()) for part in (*PARTS, "episodes")):
            raise ValueError("Expected an empty round")
        self.weights = {name: (model / name).read_bytes() for name in self.config["actor"]}
        self.queue = Queue(budget, seed, rehearse)
        self.records: dict[int, list[dict]] = {}
        self.workers: dict[str, dict] = {}
        self.frames = 0
        self.rollouts = 0
        self.started = self.finished = 0.0
        self.started_at = 0.0

    def join(self, owner: str, name: str, slots: int) -> dict:
        if not owner or not name or not 1 <= slots <= 4096:
            raise ValueError("Invalid worker")
        if not self.started:
            self.started = time.monotonic()
            self.started_at = time.time()
        if owner not in self.workers:
            self.dispatch.join(owner, slots, time.monotonic())
            print(f"{name} joined with {slots} workers at {self.frames:,} live frames", flush=True)
            self.workers[owner] = dict(
                name=name,
                slots=slots,
                join_frame=self.frames,
                frames=0,
                episodes=[],
                bytes=0,
                cpu_seconds=0,
                native_frames=0,
                rendered=0,
                peak=0,
                max_pending=0,
                stopped=False,
            )
        return self.config["actor"]

    def poll(self, owner: str, running: list[str], cpu_seconds: float, native_frames: int, rendered: int) -> dict:
        node = self.workers[owner]
        node.update(cpu_seconds=cpu_seconds, native_frames=native_frames, rendered=rendered)
        now = time.monotonic()
        limit = self.dispatch.slots(owner, node["frames"], self.config["budget"] - self.frames, now)
        jobs = self.queue.pull(owner, limit, running, now)
        node["max_pending"] = max(node["max_pending"], len(running) + len(jobs))
        node["peak"] = min(node["slots"], node["max_pending"])
        node["stopped"] = bool(self.finished) and not running
        if node["stopped"] and all(w["stopped"] for w in self.workers.values()):
            self.drained.set()
        return dict(jobs=jobs, done=bool(self.finished), more=not self.last)

    def submit(self, owner: str, ticket: str, rows: list[dict], sizes: list[int], data: bytes) -> bool:
        self.queue.expire(time.monotonic())
        lease = self.queue.leases.get(ticket)
        if not lease or lease.owner != owner:
            return False
        key, mode, track, delay, seed, budget, standard = self.queue.args(lease.index, lease.budget)
        count = legs(track, standard)
        if not 1 <= len(rows) <= count or len(sizes) != len(rows) * len(PARTS):
            raise ValueError("Missing races or traces")
        if any(type(s) is not int or s <= 0 for s in sizes) or sum(sizes) != len(data):
            raise ValueError("Truncated result")
        used = 0
        for leg, row in enumerate(rows):
            course = track + max(leg - 1, 0)
            race = "final" if leg else "challenge"
            name = f"{mode}{course}-{delay}-{key}-{race}.npz"
            expect = dict(index=key, mode=mode, track=course, delay=delay, seed=seed, race=race, file=name)
            if self.plan != FULL_SEARCH:
                expect["depth"] = self.plan.for_race(mode, course, bool(leg))
            if any(row.get(k) != v for k, v in expect.items()):
                raise ValueError(f"Result does not match assignment {key}")
            frames = row["frames"]
            if type(frames) is not int or not 0 < frames <= min(LIMIT, budget - used):
                raise ValueError(f"Invalid frame count for {key}")
            used += frames
            more = leg + 1 < count and used < budget and row["rank"] in (1, 2, 3)
            if more != (leg + 1 < len(rows)) or (row["cutoff"] and used != budget):
                raise ValueError(f"Incomplete episode {key}")
        stats = totals(rows)
        offset = 0
        lengths = iter(sizes)
        for row in rows:
            for part in PARTS:
                end = offset + next(lengths)
                path = self.folder / part / row["file"]
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(memoryview(data)[offset:end])
                tmp.replace(path)
                offset = end
        write_json(self.folder / "episodes" / f"{key:06}.json", rows)
        self.queue.complete(ticket, used)
        self.records[key] = rows
        if self.on_episode is not None:
            self.on_episode(rows)
        self.frames += used
        self.rollouts += stats["rollouts"]
        node = self.workers[owner]
        node["episodes"].append(key)
        node["frames"] += used
        node["bytes"] += len(data)
        if self.frames == self.config["budget"] or len(self.records) % 16 == 1:
            self.snapshot()
        return True

    def snapshot(self) -> None:
        rows = [r for key in sorted(self.records) for r in self.records[key]]
        stats = totals(rows)
        elapsed = time.monotonic() - self.started
        budget = self.config["budget"]
        if (
            stats["rollouts"] != self.rollouts
            or stats["frames"] != self.frames
            or self.frames != sum(w["frames"] for w in self.workers.values())
        ):
            raise RuntimeError("Inconsistent distributed frame count")
        hosts = [{k: v for k, v in w.items() if k != "episodes"} for w in self.workers.values()]
        write_json(
            self.folder / "progress.json", dict(**stats, elapsed=elapsed, hosts=hosts, expired=self.queue.expired)
        )
        print(
            f"{self.frames:,}/{budget:,} live frames   {stats['first']}/{stats['completed']} firsts   "
            f"{stats['clean_first']} clean   {self.frames / elapsed:,.0f} live frames/s   {elapsed:.1f}s",
            flush=True,
        )
        if self.frames != budget:
            self.log_rates()
        else:
            if any(self.queue.free) or any(self.queue.active):
                raise RuntimeError("Unresolved frame reservations")
            write_json(self.folder / "races.json", rows)
            if self.on_episode is not None:
                write_json(self.folder / "order.json", list(self.records))
            write_json(self.folder / "collected.json", stats)
            self.finished = time.monotonic()
            self.collected.set()

    def status(self) -> dict:
        if not self.started:
            return dict(stage="waiting")
        wall = (self.finished or time.monotonic()) - self.started
        hosts = []
        for worker in self.workers.values():
            fields = {k: v for k, v in worker.items() if k != "episodes"}
            hosts.append(dict(**fields, fps=worker["frames"] / wall))
        native = sum(w["native_frames"] for w in hosts)
        counts = {k: sum(w[k] for w in hosts) for k in ("rendered", "cpu_seconds", "bytes")}
        return dict(
            stage="collected" if self.finished else "collecting",
            round=self.folder.name,
            budget=self.config["budget"],
            started_at=self.started_at,
            wall_seconds=wall,
            **collection_rates(self.frames, native, wall, complete=self.drained.is_set()),
            rollouts=self.rollouts,
            simulations_per_second=self.rollouts / wall,
            expired=self.queue.expired,
            hosts=hosts,
            **counts,
        )

    def log_rates(self) -> dict:
        report = self.status()
        with (self.folder / "throughput.jsonl").open("a") as out:
            print(json.dumps(report, allow_nan=False), file=out)
        return report

    def report(self) -> None:
        report = self.log_rates()
        for host, node in zip(report["hosts"], self.workers.values(), strict=True):
            host["episodes"] = node["episodes"]
        write_json(self.folder / "distributed.json", report)
        print(f"{self.folder.name} collection   {format_rates(report)}", flush=True)
