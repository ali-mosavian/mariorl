"""Short-horizon PUCT with shared emulator prefixes and an optional policy/value guide."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from dataclasses import field
from typing import Protocol

import numpy as np

from mario_rl.outcomes import Result

from .game import FRAME_SKIP
from .game import Console
from .game import Signal
from .moves import CHUNK
from .moves import WIDTH
from .moves import propose
from .observation import Scene
from .observation import observe
from .overworld import Course
from .overworld import finish
from .traces import Trace
from .traces import record

DEPTH = 3
SIMULATIONS = 16


class Guide(Protocol):
    def action(self, state: bytes) -> int: ...
    def value(self, state: bytes) -> float: ...


@dataclass(slots=True)
class Node:
    snapshot: np.ndarray
    scene: Scene
    previous: int
    edge: int = -1
    pads: bytes = b""
    terminal: Result | None = None
    estimate: float | None = None
    options: list[bytes] = field(default_factory=list)
    children: dict[int, Node] = field(default_factory=dict)
    visits: int = 0
    total: float = 0

    @property
    def mean(self) -> float:
        return self.total / self.visits

    def choose(self, rng: random.Random, guided: bool, rollout: bool, preview: bool) -> int:
        if not self.options:
            self.options = propose(self.scene, self.previous, rng, guided=guided)
        if preview:
            return 0
        if rollout:
            if guided and rng.random() < 0.65:
                return 0
            return rng.randrange(WIDTH)
        if len(self.children) < WIDTH:
            return next(i for i in range(WIDTH) if i not in self.children)
        exploration = 1.4 * math.sqrt(self.visits)

        def puct(index: int) -> float:
            child = self.children[index]
            prior = (0.5 * (index == 0) + 0.5 / WIDTH) if guided else 1 / WIDTH
            return child.mean + exploration * prior / (1 + child.visits)

        return max(self.children, key=puct)


def expand(game: Console, course: Course, parent: Node, proposal: bytes, actor: Guide | None, trace: Trace) -> Node:
    game.restore(parent.snapshot)
    data = bytearray()
    pads = bytearray()
    previous = parent.previous
    for i in range(CHUNK):
        state = observe(game, previous)
        if proposal:
            pad = proposal[i]
        else:
            assert actor is not None
            pad = actor.action(state)
        elapsed = game.hold(pad, FRAME_SKIP)
        record(data, state, pad, elapsed)
        pads.extend([pad] * elapsed)
        previous = pad
        if game.signal():
            break
    node = Node(game.save(), Scene.read(game), previous, trace.edge(parent.edge, data), bytes(pads))
    match game.signal():
        case Signal.DEATH:
            node.terminal = Result.DEATH
        case Signal.EXIT:
            won, _ = finish(game, course)
            node.terminal = Result.WIN if won else Result.CUTOFF
    return node


def progress(start: Scene, end: Scene) -> float:
    if end.room != start.room or end.transit:
        return 0.95
    if end.target:
        x, y = end.target
        height = 0 if end.pickup else 32
        distance = abs(x - end.x) + abs(y - height - end.y)
        return (0.9 if end.pickup else 0.6) - min(1.0, distance / 192)
    if end.automatic and end.scroll > start.scroll:
        # Keep room to react on both sides while the camera forces forward movement.
        return 0.5 - abs(end.x - end.scroll - 128) / 256
    dx = end.x - start.x
    climb = math.tanh((start.y - end.y) / 80)
    return 0.8 * math.tanh(dx / 160) + 0.23 * climb + 0.06 * end.grounded - max(0, end.y - 384) / 120


def stationary(start: Scene, end: Scene) -> bool:
    return (
        end.room == start.room
        and not end.transit
        and end.scroll == start.scroll
        and abs(end.x - start.x) < 8
        and abs(end.y - start.y) < 8
    )


def evaluate(start: Scene, leaf: Node) -> tuple[Result, float]:
    if leaf.terminal is not None:
        return leaf.terminal, 1.0 if leaf.terminal == Result.WIN else -1.0
    end = leaf.scene
    score = progress(start, end)
    if leaf.estimate is not None:
        score = 0.75 * score + 0.25 * leaf.estimate
    stalled = stationary(start, end)
    return (Result.STALL if stalled else Result.CUTOFF), max(-0.95, min(0.95, score))


@dataclass(frozen=True, slots=True)
class Choice:
    pads: bytes
    snapshot: np.ndarray
    scene: Scene
    safe: bool


@dataclass(frozen=True, slots=True)
class Rollout:
    path: list[Node]
    outcome: Result
    score: float

    def choice(self, *, entire: bool = False) -> Choice:
        last = self.path[-1] if entire else self.path[1]
        pads = b"".join(n.pads for n in self.path[1:]) if entire else last.pads
        return Choice(pads, last.snapshot, last.scene, self.path[-1].terminal is None or self.outcome == Result.WIN)


def simulate(
    game: Console,
    course: Course,
    root: Node,
    rng: random.Random,
    trace: Trace,
    actor: Guide | None,
    *,
    preview: bool,
) -> Rollout:
    path = [root]
    expanded = False
    for _ in range(DEPTH):
        node = path[-1]
        slot = node.choose(rng, actor is not None, expanded, preview)
        if slot not in node.children:
            node.children[slot] = expand(game, course, node, node.options[slot], actor, trace)
            expanded = True
        path.append(node.children[slot])
        if actor is not None:
            trace.counts["policy" if not slot else "explore"] += 1
        if path[-1].terminal is not None:
            break
    end = path[-1]
    if actor is not None and end.terminal is None and end.estimate is None:
        end.estimate = actor.value(observe(game, end.previous))
        trace.counts["values"] += 1
    outcome, score = evaluate(root.scene, end)
    trace.visit(end.edge, outcome, score)
    for node in path:
        node.visits += 1
        node.total += score
    return Rollout(path, outcome, score)


def plan(
    game: Console,
    course: Course,
    previous: int,
    rng: random.Random,
    trace: Trace,
    actor: Guide | None = None,
    simulations: int = SIMULATIONS,
    *,
    stalled: int = 0,
) -> Choice:
    root = Node(game.save(), Scene.read(game), previous)
    if simulations < 1:
        raise ValueError("Search needs a positive simulation budget")
    trials = []
    follow = False
    for visit in range(simulations):
        preview = actor is not None and visit == 0
        result = simulate(game, course, root, rng, trace, actor, preview=preview)
        if result.outcome == Result.WIN:
            return result.choice(entire=True)
        if preview:
            follow = result.path[-1].terminal is None and (stalled < DEPTH or result.outcome != Result.STALL)
        trials.append(result)
    if follow:
        trace.counts["follow"] += 1
        return trials[0].choice()
    if actor is not None and (safe := [trial for trial in trials if trial.path[-1].terminal is None]):
        # A repair can require several consecutive inputs. Replanning after the first
        # can revert to precisely the sequence that made the policy fail.
        recovery = max(safe, key=lambda trial: (trial.path[1].mean, trial.score))
        trace.counts["repairs"] += 1
        return recovery.choice(entire=True)
    return max(trials, key=lambda trial: trial.score).choice()
