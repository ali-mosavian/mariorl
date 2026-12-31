"""Run one search episode and validate its chosen inputs on a second, rendered console."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from mario_rl.outcomes import Result

from .episode import LIMIT
from .episode import search
from .episode import verify
from .game import Console
from .game import Signal
from .overworld import Course
from .search import SIMULATIONS
from .search import Guide
from .traces import Trace


@dataclass(frozen=True, slots=True)
class Start:
    course: Course
    state: bytes = field(repr=False)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.state).hexdigest()


@dataclass(frozen=True, slots=True)
class Trial:
    index: int
    seed: int
    delay: int
    budget: int = LIMIT
    simulations: int = SIMULATIONS
    mistake: int | None = None


def collect(start: Start, trial: Trial, actor: Guide | None, *, teacher_plans: int = 0) -> tuple[dict, bytes]:
    game = Console()
    game.load(start.state)
    if game.hold(0, trial.delay) != trial.delay or game.signal():
        raise RuntimeError(f"Lost control before the start of {start.course.name}")
    initial = game.save().tobytes()
    trace = Trace()
    pads = search(
        game,
        start.course,
        trace,
        trial.seed,
        actor,
        teacher=teacher_plans > 0,
        budget=trial.budget,
        simulations=trial.simulations,
        max_plans=teacher_plans,
        mistake=trial.mistake,
    )
    won, extra, live = verify(initial, start.course, pads, game.save())
    if not won and game.signal() == Signal.EXIT:
        raise RuntimeError(f"Unconfirmed finish in {start.course.name}")
    if won:
        result = Result.WIN
    elif game.signal() == Signal.DEATH:
        result = Result.DEATH
    elif len(pads) >= trial.budget or teacher_plans:
        result = Result.CUTOFF
    else:
        result = Result.STALL
    data = trace.archive(live)
    row = dict(
        index=trial.index,
        course=start.course.name,
        delay=trial.delay,
        mistake=trial.mistake,
        changed=bool(trace.counts["mistake"]),
        seed=trial.seed,
        result=result.name,
        frames=len(pads),
        transition=len(extra),
        visits=len(data.visits),
        decisions=len(data.steps),
        branch_frames=int(data.steps["frames"].sum()),
        counts=dict(trace.counts),
    )
    return row, data.pack()


def buttons(live: np.ndarray) -> bytes:
    return np.repeat(live["pad"], live["frames"]).tobytes()
