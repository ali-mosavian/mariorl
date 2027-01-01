"""Store the search as a prefix tree, including cache hits and abandoned trees."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .game import Game
from .game import Level
from .game import advance
from .game import confirm_finish
from .game import terminal
from .outcomes import Result
from .policy import previous


@dataclass(slots=True, frozen=True)
class Snapshot:
    state: np.ndarray
    ram: np.ndarray
    actions: bytes
    x: int
    room: tuple[int, int]
    done: bool
    won: bool
    death: bool

    @classmethod
    def take(cls, env: Game, actions: bytes, level: Level) -> Snapshot:
        ram = env.ram_buffer().copy()
        done = terminal(env) or (env.world, env.stage) != level
        death = env.is_dead or env.is_dying
        state = env.save_state()
        won = False
        if done and env.flag_get and not death:
            won = confirm_finish(env, level, False)[0]
            death = env.is_dead or env.is_dying
            env.load_state(state)
        return cls(state, ram, actions, int(env.x_pos), (int(ram[0x74E]), int(ram[0x74F])), done, won, death)


def moving(start: Snapshot, end: Snapshot) -> bool:
    # A run-up can move left. Automatic pipe movement may reset x before the room changes.
    return end.room != start.room or abs(end.x - start.x) > 8 or end.ram[0x0E] != 8


def classify(start: Snapshot, end: Snapshot) -> Result:
    if end.won:
        return Result.WIN
    if end.death:
        return Result.DEATH
    if not end.done and len(end.actions) - len(start.actions) >= 10 and not moving(start, end):
        return Result.STALL
    return Result.CUTOFF


class Trace:
    def __init__(self, path: Path, level: Level, delay: int) -> None:
        self.path = path
        self.level = level
        self.delay = delay
        self.opening = b""
        self.exploration: Counter[str] = Counter()
        self.roots: list[np.ndarray] = []
        self.parents: list[int] = []
        self.offsets = [0]
        self.past = bytearray()
        self.ram = bytearray()
        self.actions = bytearray()
        self.leaves: list[int] = []
        self.spans: list[int] = []
        self.outcomes: list[Result] = []
        self.scores: list[float] = []

    def root(self, start: Snapshot) -> int:
        self.roots.append(start.state)
        return -len(self.roots)

    def edge(self, parent: int, start: Snapshot) -> int:
        self.parents.append(parent)
        self.past.append(previous(start.actions or self.opening))
        self.offsets.append(len(self.actions))
        return len(self.parents) - 1

    def append(self, actions: bytes, ram: bytes | memoryview) -> None:
        self.ram.extend(ram)
        self.actions.extend(actions)
        self.offsets[-1] += len(actions)

    def segment(self, parent: int, start: Snapshot, actions: bytes, ram: bytes) -> int:
        edge = self.edge(parent, start)
        self.append(actions, ram)
        return edge

    def step(self, env: Game, ram: np.ndarray, action: int) -> bool:
        self.append(bytes([action]), memoryview(ram))
        return advance(env, action) or (env.world, env.stage) != self.level

    def finish(self, edge: int, start: Snapshot, end: Snapshot, score: float) -> None:
        self.leaves.append(edge)
        self.spans.append(len(end.actions) - len(start.actions))
        self.outcomes.append(classify(start, end))
        self.scores.append(score)

    def save(self) -> None:
        if not self.leaves:
            return
        if len(self.ram) != 2048 * len(self.actions) or min(np.diff(self.offsets)) < 1:
            raise RuntimeError("Invalid tree offsets")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Delta coding keeps the large, mostly static NES RAM archive small.
        ram = np.frombuffer(self.ram, np.uint8).reshape(-1, 2048)
        delta = np.empty_like(ram)
        delta[0] = ram[0]
        np.bitwise_xor(ram[1:], ram[:-1], out=delta[1:])
        np.savez_compressed(
            self.path,
            level=self.level,
            delay=self.delay,
            roots=np.stack(self.roots),
            parent=np.asarray(self.parents, np.int32),
            offset=np.asarray(self.offsets, np.int32),
            past=np.frombuffer(self.past, np.uint8),
            delta=delta,
            actions=np.frombuffer(self.actions, np.uint8),
            leaf=np.asarray(self.leaves, np.int32),
            span=np.asarray(self.spans, np.int32),
            result=np.asarray(self.outcomes, np.uint8),
            score=np.asarray(self.scores, np.float32),
        )


def rollout(data: np.lib.npyio.NpzFile, index: int) -> tuple[np.ndarray, bytes]:
    parent = data["parent"]
    offset = data["offset"]
    actions = data["actions"]
    edge = int(data["leaf"][index])
    path = []
    while edge >= 0:
        path.append(actions[offset[edge] : offset[edge + 1]].tobytes())
        edge = int(parent[edge])
    return data["roots"][-edge - 1], b"".join(reversed(path))
