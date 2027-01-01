"""Sample a shared emulator frame meter on a monotonic clock, even during long jobs."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from threading import Event
from threading import Thread

import numpy as np


class Monitor:
    def __init__(self, path: Path, meter: np.ndarray, start: int) -> None:
        self.meter = meter
        self.start = start
        self.epoch = time.time() - self.elapsed()
        self.stop = Event()
        self.stream = path.open("w", newline="", buffering=1)
        self.writer = csv.writer(self.stream)
        self.writer.writerow(("timestamp", "elapsed", "frames", "rendered", "fps"))
        self.writer.writerow((self.epoch, 0, 0, 0, 0))
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()

    def elapsed(self) -> float:
        return (time.monotonic_ns() - self.start) / 1e9

    def sample(self) -> None:
        previous = frames = 0
        while True:
            stopping = self.stop.wait(0.5)
            elapsed = self.elapsed()
            total, rendered = map(int, self.meter[:2])
            rate = (total - frames) / max(elapsed - previous, 1e-9)
            self.writer.writerow((self.epoch + elapsed, elapsed, total, rendered, rate))
            if stopping:
                return
            previous, frames = elapsed, total

    def close(self) -> None:
        self.stop.set()
        self.thread.join()
        self.stream.close()
