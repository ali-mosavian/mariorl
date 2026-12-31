"""Keep a local process pool fed while renewing private-network frame leases."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import Future
from concurrent.futures import wait
from dataclasses import dataclass

from .runtime import Run
from .transport import Endpoint


@dataclass(frozen=True, slots=True)
class Counters:
    cpu: float
    native: int
    rendered: int

    @classmethod
    def read(cls, run: Run) -> Counters:
        return cls(run.total_cpu, *map(int, run.meter[:2]))


def work[T](
    endpoint: Endpoint,
    run: Run,
    owner: str,
    initial: Counters,
    schedule: Callable[[str, list], Future[T]],
    upload: Callable[[str, T], int],
) -> bool:
    pending: dict[Future[T], str] = {}
    accepted = frames = 0
    while True:
        batch = json.loads(
            endpoint.post(
                "poll",
                owner=owner,
                running=list(pending.values()),
                cpu_seconds=run.total_cpu - initial.cpu,
                native_frames=int(run.meter[0]) - initial.native,
                rendered=int(run.meter[1]) - initial.rendered,
            )
        )
        if batch["done"]:
            for task in pending:
                task.cancel()
            wait(pending)
            print(f"Complete. Contributed {accepted:,} episodes, {frames:,} live frames", flush=True)
            return batch["more"]
        for ticket, args in batch["jobs"].items():
            if len(ticket) != 32 or not ticket.isalnum():
                raise ValueError("Invalid lease")
            pending[schedule(ticket, args)] = ticket
        if not pending:
            time.sleep(0.1)
            continue
        ready, _ = wait(pending, timeout=0.1 if len(pending) < run.workers else 2, return_when=FIRST_COMPLETED)
        for future in ready:
            used = upload(pending.pop(future), future.result())
            if used:
                accepted += 1
                frames += used
                if accepted % 16 == 1:
                    print(f"{accepted:,} episodes   {frames:,} live frames   {run.elapsed:.1f}s", flush=True)
