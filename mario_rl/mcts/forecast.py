"""Propose short motion repairs against the acting policy's own unperturbed rollout."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import start
from mario_rl.training.interventions import Level


@dataclass(frozen=True, slots=True)
class Motion:
    x: int
    vx: int
    y: int
    vy: int
    mode: int
    facing: int
    vertical_force: int

    def distance(self, goal: Motion, offset: int) -> float:
        return (
            abs(goal.x + offset - self.x) / 256
            + 0.4 * abs(goal.vx - self.vx)
            + abs(goal.y // 256 - self.y // 256) / 2
            + 0.3 * abs(goal.vy - self.vy)
            + 2 * (self.mode != goal.mode)
            + abs(goal.vertical_force - self.vertical_force) / 4096
            + 0.4 * (self.facing != goal.facing)
        )


def signed(v: int) -> int:
    return v - 256 if v >= 128 else v


def motion(env: Any) -> Motion:
    m = env.ram_buffer()
    return Motion(
        position(env) * 256 + int(m[0x400]),
        signed(int(m[0x57])),
        int(m[0xB5]) * 65536 + int(m[0xCE]) * 256 + int(m[0x416]),
        signed(int(m[0x9F])),
        int(m[0x1D]),
        int(m[0x33]),
        int(m[0x433]),
    )


def approach(env: Any, state: np.ndarray, plan: bytes, goals: list[Motion], offset: int = 0) -> tuple[bytes, int]:
    still = len(set(goals[:6])) == 1
    width = 24 if still else 10
    frontier = [(0.0, b"", state)]
    seen = set()
    best = float("inf")
    repair = b""
    probes = 0
    for step, goal in enumerate(goals):
        candidates = {}
        for _, path, s in frontier[:width]:
            for action in dict.fromkeys((plan[step], 0, 1, 3, 6, 7, 5, 2, 4)):
                env.load_state(s)
                probes += 1
                if advance(env, action):
                    continue
                here = motion(env)
                if here in candidates or (still and goal == goals[0] and here in seen):
                    continue
                seen.add(here)
                score = here.distance(goal, offset)
                edge = path + bytes([action])
                if score < best:
                    best, repair = score, edge
                if score == 0:
                    return repair, probes
                candidates[here] = (score, edge, env.save_state())
        if not candidates:
            break
        frontier = sorted(candidates.values(), key=lambda x: x[0])
    return repair, probes


def displacement(reference: Any, sim: Any, plan: bytes, edge: bytes) -> int:
    # Returning to the same pixel can leave a different acceleration on takeoff.
    # Measure the horizontal error when both copies reach the same moving speed.
    initial = motion(reference)
    launched = False
    previous = None
    for i, button in enumerate(plan[:210]):
        if advance(reference, button) or advance(sim, edge[i] if i < len(edge) else button):
            break
        goal, actual = motion(reference), motion(sim)
        launched |= goal.vx != 0 or goal.x != initial.x
        if not launched and i > len(edge) and (actual.vx or actual.facing != goal.facing):
            break
        if launched and goal.vx and goal.vx == actual.vx:
            error = goal.x - actual.x
            if previous == error:
                return error
            previous = error
    return 0


def proposals(
    level: Level, state: np.ndarray, prefix: bytes, plan: bytes, origin: int | np.ndarray
) -> Iterator[tuple[str, bytes, int]]:
    at = len(prefix)
    if not at or len(plan) <= at or prefix[:-1] != plan[: at - 1] or prefix[-1] == plan[at - 1]:
        raise ValueError("The forecast must differ first at the exploration move")
    suffix = plan[at:]
    yield "resume", suffix, 0
    reference = start(level)
    if isinstance(origin, np.ndarray):
        # A running controller can supply the last snapshot without knowing the start delay.
        reference.load_state(origin)
        reached = not advance(reference, plan[at - 1])
    else:
        reached = idle(reference, origin) and not any(advance(reference, a) for a in plan[:at])
    if not reached:
        raise ValueError("Forecast ended before the recovery point")
    correct = reference.save_state()
    goals = []
    for a in suffix[:14]:
        if advance(reference, a):
            break
        goals.append(motion(reference))
    if not goals:
        return
    sim = start(level)
    edge, cost = approach(sim, state, suffix, goals)
    if not edge:
        return
    yield "motion", edge + suffix[len(edge) :], cost
    if len(set(goals)) != 1 or goals[0].vx:
        return
    reference.load_state(correct)
    sim.load_state(state)
    offset = displacement(reference, sim, suffix, edge)
    if 0 < abs(offset) <= 8 * 256:
        adjusted, cost = approach(sim, state, suffix, goals, offset)
        if adjusted:
            yield "adjusted", adjusted + suffix[len(adjusted) :], cost
