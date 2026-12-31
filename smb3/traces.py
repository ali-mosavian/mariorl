"""Store each explored edge once and retain the path of every rollout, including revisits."""

from __future__ import annotations

import io
import zlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from mario_rl.outcomes import Result

from .observation import INPUTS

SAMPLE = np.dtype([("state", "u1", INPUTS), ("pad", "u1"), ("frames", "u1")])
VISIT = np.dtype([("leaf", "<i4"), ("outcome", "u1"), ("score", "<f4")])
EDGE = np.dtype([("parent", "<i4"), ("end", "<i4")])


def record(data: bytearray, observation: bytes, pad: int, elapsed: int) -> None:
    data.extend(observation)
    data.append(pad)
    data.append(elapsed)


@dataclass(frozen=True, slots=True)
class Archive:
    steps: np.ndarray
    edges: np.ndarray
    visits: np.ndarray
    live: np.ndarray

    def pack(self) -> bytes:
        stream = io.BytesIO()
        np.savez(stream, steps=self.steps, edges=self.edges, visits=self.visits, live=self.live)
        return zlib.compress(stream.getvalue(), level=1)

    @classmethod
    def unpack(cls, payload: bytes) -> Archive:
        with np.load(io.BytesIO(zlib.decompress(payload)), allow_pickle=False) as data:
            return cls(**data)

    def paths(self) -> tuple[np.ndarray, np.ndarray]:
        """Indices of all steps, paired with the visit that saw them."""
        leaf = self.visits["leaf"]
        visit = np.arange(len(leaf), dtype=np.int32)
        bounds = np.r_[np.int32(0), self.edges["end"]]
        segments = []
        while len(leaf):
            segments.append((leaf, visit))
            parent = self.edges["parent"][leaf]
            keep = parent >= 0
            leaf, visit = parent[keep], visit[keep]
        edge, visit = (np.concatenate(c) for c in zip(*reversed(segments), strict=True))
        lengths = bounds[edge + 1] - bounds[edge]
        start = bounds[edge] - (lengths.cumsum() - lengths)
        step = np.repeat(start, lengths) + np.arange(lengths.sum())
        return step, np.repeat(visit, lengths)


class Trace:
    def __init__(self) -> None:
        self.samples = bytearray()
        self.edges: list[tuple[int, int]] = []
        self.visits: list[tuple[int, Result, float]] = []
        self.counts: Counter[str] = Counter()

    def edge(self, parent: int, data: bytes) -> int:
        self.samples.extend(data)
        self.edges.append((parent, len(self.samples) // SAMPLE.itemsize))
        return len(self.edges) - 1

    def visit(self, leaf: int, outcome: Result, score: float) -> None:
        self.visits.append((leaf, outcome, score))
        self.counts[outcome.name] += 1

    def archive(self, live: bytes) -> Archive:
        return Archive(
            np.frombuffer(self.samples, SAMPLE),
            np.array(self.edges, EDGE),
            np.array(self.visits, VISIT),
            np.frombuffer(live, SAMPLE),
        )
