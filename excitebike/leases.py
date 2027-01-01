"""Allocate independent episodes without changing the order or frame budget of a seeded stream."""

from __future__ import annotations

from dataclasses import dataclass

from mario_rl.leases import LEASE_SECONDS as LEASE_SECONDS
from mario_rl.leases import FrameQueue

from .collect import STREAMS
from .collect import quotas
from .collect import race_args
from .game import LIMIT
from .riding import legs


class Queue(FrameQueue):
    def __init__(self, budget: int, seed: int, rehearse: bool = False) -> None:
        self.seed = seed
        self.rehearse = rehearse
        super().__init__(quotas(budget))

    def args(self, index: int, budget: int) -> tuple:
        return race_args(self.seed, index, budget, self.rehearse)

    def limit(self, index: int, left: int) -> int:
        _, _, track, _, _, _, standard = self.args(index, left)
        return legs(track, standard) * LIMIT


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
