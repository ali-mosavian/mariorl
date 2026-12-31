"""A teacher may rewind. Self-play and greedy evaluation always finish on the first life."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from .game import FRAME_SKIP
from .game import Console
from .observation import Scene
from .observation import observe
from .overworld import Course
from .overworld import finish
from .search import SIMULATIONS
from .search import Guide
from .search import plan
from .traces import Trace
from .traces import record

LIMIT = 6400


@dataclass(slots=True, frozen=True)
class Mark:
    length: int
    snapshot: np.ndarray
    scene: Scene


def advanced(start: Scene, end: Scene) -> bool:
    if end.target:
        return end.target != start.target or end.y != start.y or abs(end.x - start.x) > 4
    return end.room != start.room or end.transit or end.x > start.x + 4 or end.scroll > start.scroll


def search(
    game: Console,
    course: Course,
    trace: Trace,
    seed: int,
    actor: Guide | None = None,
    *,
    teacher: bool = False,
    budget: int = LIMIT,
    simulations: int = SIMULATIONS,
    max_plans: int = 1024,
) -> bytes:
    rng = random.Random(seed)
    pads = bytearray()
    anchors = [Mark(0, game.save(), Scene.read(game))]
    stalled = 0
    for _ in range(max_plans if teacher else budget):
        anchor = anchors[-1]
        choice = plan(game, course, pads[-1] if pads else 0, rng, trace, actor, simulations)
        stalled = 0 if advanced(anchor.scene, choice.scene) else stalled + 1
        if teacher and (not choice.safe or stalled >= 10):
            del anchors[max(1, len(anchors) - stalled - rng.randint(2, 8)) :]
            del pads[anchors[-1].length :]
            game.restore(anchors[-1].snapshot)
            trace.counts["rewinds"] += 1
            stalled = 0
            continue
        take = min(len(choice.pads), budget - len(pads))
        pads.extend(choice.pads[:take])
        if take == len(choice.pads):
            game.restore(choice.snapshot)
        else:
            game.restore(anchor.snapshot)
            game.replay(choice.pads[:take])
        if game.signal() or len(pads) >= budget or stalled >= 18:
            break
        anchors.append(Mark(len(pads), choice.snapshot, choice.scene))
    return bytes(pads)


def verify(start: bytes, course: Course, inputs: bytes, expected: np.ndarray) -> tuple[bool, bytes, bytes]:
    game = Console(render=True)
    game.load(start)
    live = bytearray()
    previous = 0
    for i in range(0, len(inputs), FRAME_SKIP):
        if game.signal():
            raise RuntimeError("Inputs after termination")
        pad = inputs[i]
        n = min(len(inputs) - i, FRAME_SKIP)
        if inputs[i : i + n] != bytes([pad]) * n:
            raise RuntimeError("Controller changed inside a decision")
        state = observe(game, previous)
        elapsed = game.hold(pad, n)
        record(live, state, pad, elapsed)
        previous = pad
    if not np.array_equal(game.save(), expected):
        raise RuntimeError(f"Rendered replay diverged on {course.name}")
    won, extra = finish(game, course)
    return won, extra, bytes(live)
