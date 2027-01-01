"""Course-balanced live frame quotas and acceptance of self-play traces."""

from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from threading import Event

from mario_rl.leases import FrameQueue
from mario_rl.rates import collection_rates
from mario_rl.rates import format_rates
from mario_rl.runtime import write_json

from .collect import Start
from .collect import Trial
from .episode import LIMIT
from .metrics import scores
from .scenarios import TRAIN_DELAYS
from .scenarios import TRAIN_MISTAKES
from .traces import Archive


class Queue(FrameQueue):
    def __init__(self, budget: int, courses: int, seed: int, simulations: int) -> None:
        self.seed = seed
        self.simulations = simulations
        super().__init__([budget // courses + (i < budget % courses) for i in range(courses)])

    def limit(self, index: int, left: int) -> int:
        return LIMIT

    def args(self, index: int, budget: int) -> tuple:
        turn, course = divmod(index, self.streams)
        delay = TRAIN_DELAYS[(turn + self.seed) % len(TRAIN_DELAYS)]
        cycle, offset = divmod(turn, len(TRAIN_DELAYS))
        seed = self.seed + index
        mistake = random.Random(seed).choice(TRAIN_MISTAKES) if (cycle + offset) % 2 else None
        trial = Trial(index, seed, delay, budget, self.simulations, mistake)
        return course, asdict(trial)


class Round:
    def __init__(
        self,
        folder: Path,
        source: Path,
        checkpoint: Path,
        levels: list[Start],
        budget: int,
        seed: int,
        simulations: int,
        *,
        last: bool,
    ) -> None:
        self.folder = folder
        (folder / "traces").mkdir(parents=True)
        self.assets = {name: (source / name).read_bytes() for name in ("catalog.json", "campaign.bin")}
        self.assets["policy.pt"] = checkpoint.read_bytes()
        self.digests = {key: hashlib.sha256(data).hexdigest() for key, data in self.assets.items()}
        self.levels = levels
        self.queue = Queue(budget, len(levels), seed, simulations)
        self.last = last
        self.budget = budget
        self.frames = 0
        self.started = time.monotonic()
        self.elapsed = 0.0
        self.hosts: dict[str, dict] = {}
        self.rows: dict[int, dict] = {}
        self.drained = Event()
        self.next_log = 0

    def join(self, owner: str, name: str, slots: int) -> dict:
        if not owner or not name or not 1 <= slots <= 4096:
            raise ValueError("Invalid worker")
        self.hosts.setdefault(owner, dict(name=name, slots=slots, live=0, native=0, rendered=0, cpu=0, done=False))
        return self.digests

    def poll(self, owner: str, running: list[str], cpu_seconds: float, native_frames: int, rendered: int) -> dict:
        if owner not in self.hosts:
            return dict(done=True, more=True)
        host = self.hosts[owner]
        host.update(native=native_frames, rendered=rendered, cpu=cpu_seconds)
        if self.elapsed:
            host["done"] = True
            if all(h["done"] for h in self.hosts.values()):
                self.drained.set()
            return dict(done=True, more=not self.last)
        jobs = self.queue.pull(owner, host["slots"], running, time.monotonic())
        return dict(done=False, jobs=jobs)

    def submit(self, owner: str, ticket: str, row: dict, data: bytes) -> bool:
        self.queue.expire(time.monotonic())
        lease = self.queue.leases.get(ticket)
        if not lease or lease.owner != owner:
            return False
        level, args = self.queue.args(lease.index, lease.budget)
        if row["course"] != self.levels[level].course.name or any(
            row[k] != args[k] for k in ("seed", "delay", "index", "mistake")
        ):
            raise ValueError("Mismatched episode")
        archive = Archive.unpack(data)
        archive.check(row)
        frames = row["frames"]
        if not 0 < frames <= lease.budget:
            raise ValueError("Invalid live frame budget")
        (self.folder / "traces" / f"{lease.index}.z").write_bytes(data)
        self.queue.complete(ticket, frames)
        host = self.hosts[owner]
        host["live"] += frames
        self.rows[lease.index] = dict(row, host=host["name"])
        with (self.folder / "accepted.jsonl").open("a") as stream:
            stream.write(json.dumps(self.rows[lease.index], allow_nan=False) + "\n")
        self.frames += frames
        if self.frames == self.budget:
            self.elapsed = time.monotonic() - self.started
        if self.frames >= self.next_log or self.elapsed:
            status = self.status()
            write_json(self.folder / "status.json", status)
            print(
                f"{self.folder.name}   {self.frames:,}/{self.budget:,} live frames   "
                f"{len(self.rows)} episodes   {status['live_fps']:,.0f} live frames/s",
                flush=True,
            )
            self.next_log = self.frames + max(20_000, self.budget // 50)
        return True

    def status(self) -> dict:
        elapsed = self.elapsed or time.monotonic() - self.started
        hosts = [host.copy() for host in self.hosts.values()]
        native = sum(host["native"] for host in hosts)
        return dict(
            budget=self.budget,
            frames=self.frames,
            seconds=elapsed,
            **collection_rates(self.frames, native, elapsed, complete=self.drained.is_set()),
            rendered=sum(host["rendered"] for host in hosts),
            hosts=hosts,
            expired=self.queue.expired,
            visits=sum(r["visits"] for r in self.rows.values()),
            branch_frames=sum(r["branch_frames"] for r in self.rows.values()),
            **(scores(list(self.rows.values())) if self.rows else {}),
        )

    def save(self) -> None:
        if self.frames != self.budget or self.queue.leases or any(self.queue.free):
            raise RuntimeError("Incomplete self-play round")
        write_json(self.folder / "episodes.json", [self.rows[i] for i in sorted(self.rows)])
        status = self.status()
        write_json(self.folder / "status.json", status)
        print(f"{self.folder.name} collection   {format_rates(status)}", flush=True)
