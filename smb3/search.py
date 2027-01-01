"""Short-horizon PUCT with shared emulator prefixes and an optional policy/value guide."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from mario_single_env import smb3 as native

from mario_rl.outcomes import Result

from .game import Console
from .game import Signal
from .moves import propose
from .navigation import Focus
from .observation import Scene
from .observation import observe
from .overworld import Course
from .overworld import finish
from .rewards import TimeBonus
from .rewards import finish_time
from .traces import Trace

DEPTH = native.depth
SIMULATIONS = native.simulations
STALL_LIMIT = 18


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
    time_left: int | None = None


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


def evaluate(start: Scene, leaf: Node, focus: Focus | None = None) -> tuple[Result, float]:
    if leaf.terminal is not None:
        return leaf.terminal, 1.0 if leaf.terminal == Result.WIN else -1.0
    end = leaf.scene
    score = progress(start, end)
    if focus is not None:
        score = focus.score(start, end, score)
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


@dataclass(slots=True)
class Rollouts:
    game: Console
    course: Course
    rng: random.Random
    trace: Trace
    actor: Guide | None
    focus: Focus | None
    bonus: TimeBonus | None = None

    @property
    def rank_wins(self) -> bool:
        return self.bonus is not None

    @property
    def stride(self) -> int:
        # Leave one segment of lookahead after committing to a safe route.
        return DEPTH - 1 if self.focus is not None else 1

    def proposals(self, parent: Node) -> list[bytes]:
        if self.focus is not None:
            return self.focus.proposals(parent.scene, parent.previous, self.rng)
        return propose(parent.scene, parent.previous, self.rng, guided=self.actor is not None)

    def edge(self, parent: Node, data: bytes, pads: bytes, signal: Signal) -> Node:
        # Keep the pre-transition state. Confirming a clear can run several hundred frames ahead.
        node = Node(self.game.save(), Scene.read(self.game), pads[-1], self.trace.edge(parent.edge, data), pads)
        if self.bonus is not None:
            node.time_left = finish_time(self.game.ram, parent.time_left)
        match signal:
            case Signal.DEATH:
                node.terminal = Result.DEATH
            case Signal.EXIT:
                won, _ = finish(self.game, self.course)
                node.terminal = Result.WIN if won else Result.CUTOFF
        return node

    def visit(self, root: Node, leaf: Node) -> tuple[float, bool, bool]:
        if self.actor is not None and leaf.terminal is None and leaf.estimate is None:
            leaf.estimate = self.actor.value(observe(self.game, leaf.previous))
            self.trace.counts["values"] += 1
        outcome, score = evaluate(root.scene, leaf, self.focus)
        if self.bonus is not None:
            score = self.bonus.target(outcome, score, leaf.time_left)
        self.trace.visit(leaf.edge, outcome, score)
        return score, outcome == Result.WIN, outcome == Result.STALL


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
    focus: Focus | None = None,
    bonus: TimeBonus | None = None,
) -> Choice:
    root = Node(game.save(), Scene.read(game), previous)
    if bonus is not None:
        bonus.observe(game.ram)
        root.time_left = bonus.stopped
    rollouts = Rollouts(game, course, rng, trace, actor, focus, bonus)
    # A short wait can be intentional. Repair a safe preview only if the
    # observed wait plus that preview would reach the episode's stall limit.
    repair_stall = stalled + DEPTH >= STALL_LIMIT
    node, segments, safe, counts = game.planner.plan(game.render, root, rollouts, simulations, repair_stall)
    trace.counts.update(counts)
    return Choice(b"".join(segments), node.snapshot, node.scene, safe)
