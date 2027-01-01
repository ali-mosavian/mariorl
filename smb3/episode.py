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
from .scenarios import perturb
from .search import SIMULATIONS
from .search import Guide
from .search import plan
from .search import stationary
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
    mistake: int | None = None,
) -> bytes:
    if mistake is not None and (actor is None or teacher or mistake < 1):
        raise ValueError("A forced mistake needs a positive decision index in guided self-play")
    interrupt = budget if mistake is None else min(budget, mistake * FRAME_SKIP)
    rng = random.Random(seed)
    pads = bytearray()
    anchors = [Mark(0, game.save(), Scene.read(game))]
    stalled = 0
    for _ in range(max_plans if teacher else budget):
        anchor = anchors[-1]
        if len(pads) == interrupt:
            assert actor is not None
            pad = perturb(actor.action(observe(game, pads[-1])))
            pads.extend([pad] * game.hold(pad, min(FRAME_SKIP, budget - len(pads))))
            trace.counts["mistake"] += 1
            if game.signal() or len(pads) == budget:
                break
            interrupt = budget
            anchors.append(Mark(len(pads), game.save(), Scene.read(game)))
            stalled = 0
            continue
        choice = plan(game, course, pads[-1] if pads else 0, rng, trace, actor, simulations, stalled=stalled)
        moving = advanced(anchor.scene, choice.scene) if teacher else not stationary(anchor.scene, choice.scene)
        stalled = 0 if moving else stalled + 1
        if teacher and (not choice.safe or stalled >= 10):
            del anchors[max(1, len(anchors) - stalled - rng.randint(2, 8)) :]
            del pads[anchors[-1].length :]
            game.restore(anchors[-1].snapshot)
            trace.counts["rewinds"] += 1
            stalled = 0
            continue
        take = min(len(choice.pads), interrupt - len(pads))
        pads.extend(choice.pads[:take])
        if take == len(choice.pads):
            game.restore(choice.snapshot)
            anchor = Mark(len(pads), choice.snapshot, choice.scene)
        else:
            game.restore(anchor.snapshot)
            game.replay(choice.pads[:take])
            anchor = Mark(len(pads), game.save(), Scene.read(game))
        if game.signal() or len(pads) >= budget or stalled >= 18:
            break
        anchors.append(anchor)
    return bytes(pads)


def play_inputs(game: Console, inputs: bytes) -> bytes:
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
    return bytes(live)


def verify(start: bytes, course: Course, inputs: bytes, expected: np.ndarray) -> tuple[bool, bytes, bytes]:
    game = Console(render=True)
    game.load(start)
    live = play_inputs(game, inputs)
    if not np.array_equal(game.save(), expected):
        raise RuntimeError(f"Rendered replay diverged on {course.name}")
    won, extra = finish(game, course)
    return won, extra, live
