"""Allocate independent episodes without changing the order or frame budget of a seeded stream."""

from __future__ import annotations

import secrets
from collections import deque
from dataclasses import dataclass

from .collect import STREAMS
from .collect import quotas
from .collect import race_args
from .game import LIMIT
from .riding import legs

LEASE_SECONDS = 60


@dataclass(slots=True)
class Lease:
    owner: str
    expires: float
    index: int
    budget: int


class Queue:
    def __init__(self, budget: int, seed: int, rehearse: bool = False) -> None:
        self.seed = seed
        self.rehearse = rehearse
        self.free = quotas(budget)
        self.turn = [0] * STREAMS
        self.active = [0] * STREAMS
        self.leases: dict[str, Lease] = {}
        self.retry: deque[tuple[int, int]] = deque()
        self.expired = 0

    def args(self, index: int, budget: int) -> tuple:
        return race_args(self.seed, index, budget, self.rehearse)

    def reserve(self) -> tuple[int, int] | None:
        if self.retry:
            return self.retry.popleft()
        # Multiple turns can run together if even the longest race cannot spend a later turn's frames.
        # Only the last, possibly truncated, turn must wait for all earlier refunds.
        for stream in sorted(range(STREAMS), key=self.free.__getitem__, reverse=True):
            left = self.free[stream]
            if not left:
                break
            index = self.turn[stream] * STREAMS + stream
            _, _, track, _, _, _, standard = self.args(index, left)
            limit = legs(track, standard) * LIMIT
            if left < limit and self.active[stream]:
                continue
            budget = min(limit, left)
            self.free[stream] -= budget
            self.active[stream] += 1
            self.turn[stream] += 1
            return index, budget
        return None

    def expire(self, now: float) -> None:
        for ticket, lease in list(self.leases.items()):
            if lease.expires <= now:
                self.retry.append((lease.index, lease.budget))
                self.expired += 1
                del self.leases[ticket]

    def pull(self, owner: str, slots: int, running: list[str], now: float) -> dict[str, tuple]:
        self.expire(now)
        jobs = {}
        for ticket, lease in self.leases.items():
            if lease.owner == owner:
                lease.expires = now + LEASE_SECONDS
                # A lost response must give the same assignments on retry.
                if ticket not in running:
                    jobs[ticket] = self.args(lease.index, lease.budget)
        while len(running) + len(jobs) < slots:
            task = self.reserve()
            if task is None:
                break
            token = secrets.token_hex(16)
            self.leases[token] = Lease(owner, now + LEASE_SECONDS, *task)
            jobs[token] = self.args(*task)
        return jobs

    def complete(self, ticket: str, used: int) -> None:
        lease = self.leases[ticket]
        if not 0 < used <= lease.budget:
            raise ValueError(f"Bad frame count for episode {lease.index}")
        stream = lease.index % STREAMS
        self.free[stream] += lease.budget - used
        self.active[stream] -= 1
        del self.leases[ticket]


@dataclass(slots=True)
class Host:
    slots: int
    joined: float
    polled: float
    rate: float = 0


class Dispatch:
    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.hosts: dict[str, Host] = {}

    def join(self, owner: str, slots: int, now: float) -> None:
        self.hosts[owner] = Host(slots, now, now)

    def slots(self, owner: str, frames: int, remaining: int, now: float) -> int:
        host = self.hosts[owner]
        host.polled = now
        host.rate = frames / (host.slots * max(1.0, now - host.joined))
        active = [h for h in self.hosts.values() if now - h.polled < 5]
        capacity = sum(h.slots for h in active)
        if remaining > 2 * LIMIT * capacity:
            # A small queue covers the upload of the preceding episode.
            return host.slots + host.slots // 6
        # The last turns are serialized within each stream. A slow host can
        # otherwise reclaim the same stream on every refund while fast slots idle.
        if remaining < min(self.budget / 2, 2 * LIMIT * STREAMS + LIMIT * capacity // 3):
            if host.rate < 0.8 * max(h.rate for h in active):
                return 0
        return host.slots
