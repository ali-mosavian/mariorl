"""Store each explored edge once and retain the path of every rollout, including revisits."""

from __future__ import annotations

import io
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

from mario_rl.outcomes import Result

from .game import FRAME_SKIP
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
        try:
            with np.load(io.BytesIO(zlib.decompress(payload)), allow_pickle=False) as data:
                archive = cls(**data)
        except (TypeError, zipfile.BadZipFile, zlib.error, EOFError) as error:
            raise ValueError("Invalid trace archive") from error
        archive.validate()
        return archive

    def validate(self) -> None:
        for array, expected in ((self.steps, SAMPLE), (self.edges, EDGE), (self.live, SAMPLE), (self.visits, VISIT)):
            if array.ndim != 1 or array.dtype != expected:
                raise ValueError("Incompatible trace format")
        # Parents are strictly earlier. Otherwise path reconstruction may never terminate.
        parent, end = self.edges["parent"], self.edges["end"]
        if (
            not len(parent)
            or (parent < -1).any()
            or (parent >= np.arange(len(parent))).any()
            or end[0] <= 0
            or end[-1] != len(self.steps)
            or (end[1:] <= end[:-1]).any()
        ):
            raise ValueError("Invalid search edges")
        leaf, score = self.visits["leaf"], self.visits["score"]
        if (
            not len(leaf)
            or (leaf < 0).any()
            or (leaf >= len(parent)).any()
            or (self.visits["outcome"] >= len(Result)).any()
            or not (np.abs(score) <= 1).all()
        ):
            raise ValueError("Invalid rollout result")
        for samples in (self.steps, self.live):
            durations = samples["frames"]
            if (durations == 0).any() or (durations > FRAME_SKIP).any():
                raise ValueError("Invalid controller duration")
        if (self.live["frames"][:-1] != FRAME_SKIP).any():
            raise ValueError("Controller changed within a decision")

    def check(self, row: dict) -> None:
        counts = np.bincount(self.visits["outcome"], minlength=len(Result))
        if (
            len(self.visits) != row["visits"]
            or len(self.steps) != row["decisions"]
            or self.live["frames"].sum() != row["frames"]
            or self.steps["frames"].sum() != row["branch_frames"]
            or any(counts[r] != row["counts"].get(r.name, 0) for r in Result)
        ):
            raise ValueError("Incomplete search trace")
        if row["result"] not in Result.__members__ or (
            row["result"] == Result.WIN.name and (not counts[Result.WIN] or not row["transition"])
        ):
            raise ValueError("Unconfirmed result")
        mistake = row.get("mistake")
        if bool(row.get("changed")) != (mistake is not None and 0 <= mistake < len(self.live)):
            raise ValueError("Inconsistent forced action")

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

    def truncate(self) -> None:
        # A limit may interrupt expansion before the leaf receives a score.
        completed = max((leaf for leaf, _, _ in self.visits), default=-1) + 1
        del self.edges[completed:]
        end = self.edges[-1][1] if self.edges else 0
        del self.samples[end * SAMPLE.itemsize :]

    def archive(self, live: bytes) -> Archive:
        return Archive(
            np.frombuffer(self.samples, SAMPLE),
            np.array(self.edges, EDGE),
            np.array(self.visits, VISIT),
            np.frombuffer(live, SAMPLE),
        )
