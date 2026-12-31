"""Seeded, refundable frame budgets and expiring worker leases."""

from __future__ import annotations

import secrets
from abc import ABC
from abc import abstractmethod
from collections import deque
from dataclasses import dataclass

LEASE_SECONDS = 60


@dataclass(slots=True)
class Lease:
    owner: str
    expires: float
    index: int
    budget: int


class FrameQueue(ABC):
    def __init__(self, budgets: list[int]) -> None:
        self.free = budgets.copy()
        self.streams = len(budgets)
        self.turn = [0] * self.streams
        self.active = [0] * self.streams
        self.leases: dict[str, Lease] = {}
        self.retry: deque[tuple[int, int]] = deque()
        self.expired = 0

    @abstractmethod
    def args(self, index: int, budget: int) -> tuple:
        raise NotImplementedError

    @abstractmethod
    def limit(self, index: int, left: int) -> int:
        raise NotImplementedError

    def reserve(self) -> tuple[int, int] | None:
        if self.retry:
            return self.retry.popleft()
        # Multiple turns can run together if even the longest episode cannot spend a later turn's frames.
        # Only the last, possibly truncated, turn must wait for all earlier refunds.
        for stream in sorted(range(self.streams), key=self.free.__getitem__, reverse=True):
            left = self.free[stream]
            if not left:
                break
            index = self.turn[stream] * self.streams + stream
            limit = self.limit(index, left)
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
        stream = lease.index % self.streams
        self.free[stream] += lease.budget - used
        self.active[stream] -= 1
        del self.leases[ticket]
