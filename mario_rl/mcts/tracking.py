"""Rejoin the acting policy's predicted motion after a change to an in-flight command."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import start
from mario_rl.mcts.forecast import motion
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import end_state
from mario_rl.training.interventions import Level

PROBE_LIMIT = 3600
WIDTH = 5
SLACK = 7
DEPTH = 10


@dataclass(frozen=True, slots=True)
class Pose:
    x: float
    y: float
    vx: int
    vy: float
    air: int
    direction: int
    gravity: int
    player: int
    room: int
    facing: int

    def distance(self, goal: Pose) -> float:
        return (
            abs(self.x - goal.x)
            + abs(self.y - goal.y) * 0.68
            + abs(self.vx - goal.vx) * 0.55
            + abs(self.vy - goal.vy) * 2.1
            + 2 * (self.air != goal.air)
            + 0.4 * (self.direction != goal.direction)
            + 0.3 * (self.gravity != goal.gravity)
            + 2 * (self.player != goal.player)
            + 20 * (self.room != goal.room)
            + 0.15 * (self.facing != goal.facing)
        )


def pose(env: Any) -> Pose:
    m = motion(env)
    r = env.ram_buffer()
    return Pose(
        m.x / 256,
        m.y / 256,
        m.vx,
        m.vy + m.vertical_force / 256,
        m.mode,
        int(r[0x45]),
        int(r[0x709]),
        int(env.player_state),
        int(r[0x74F]),
        m.facing,
    )


def closest(here: Pose, goals: list[Pose], previous: int, step: int) -> tuple[float, int]:
    lo = max(0, previous - 1, step - SLACK)
    hi = min(len(goals), previous + 4, step + SLACK + 1)
    if lo >= hi:
        return 1e5, min(len(goals) - 1, previous + 1)
    return min(
        (here.distance(goals[k]) + abs(k - step) * 0.65 + abs(k - previous - 1) * 0.45, k) for k in range(lo, hi)
    )


@dataclass(frozen=True, slots=True)
class Candidate:
    score: float
    controls: bytes
    phase: int
    state: np.ndarray
    cost: float


def explore(
    env: Any, source: Candidate, step: int, plan: bytes, goals: list[Pose], budget: int, level: Level
) -> tuple[Candidate | None, int, bool]:
    frontier = [source]
    best = None
    probes = 0
    for offset in range(DEPTH):
        candidates = {}
        for node in frontier:
            i = node.phase
            if i >= len(goals):
                continue
            for action in dict.fromkeys((plan[i], 3, 4, 0, 6, 5, 1, 2, 7)):
                if probes >= budget:
                    break
                probes += 1
                env.load_state(node.state)
                edge = node.controls + bytes([action])
                if advance(env, action):
                    if env.flag_get and end_state(env, level, False)[0] == End.WIN:
                        return Candidate(0.0, edge, i, node.state, 0.0), probes, True
                    continue
                here = pose(env)
                gap, k = closest(here, goals, i, step + offset + 1)
                cost = node.cost * 0.8 + min(gap, 35) * 0.12 + (action != plan[i]) * 0.28
                score = gap + cost
                # A released jump and a held jump at the same pose can have different futures.
                key = (here, k, action in (2, 4, 5))
                if key in candidates and candidates[key].score <= score:
                    continue
                candidates[key] = Candidate(score, edge, k, env.save_state(), cost)
        if not candidates:
            break
        frontier = sorted(candidates.values(), key=lambda x: x.score)[:WIDTH]
        best = frontier[0]
        if (best.score < 0.95 and offset >= 2) or probes >= budget:
            break
    return best, probes, False


def track(level: Level, before: np.ndarray, changed: np.ndarray, plan: bytes) -> tuple[bytes, int]:
    # The forecast includes the intended input. The changed NES is one step ahead.
    ref = start(level)
    ref.load_state(before)
    goals = [pose(ref)]
    for action in plan:
        if advance(ref, action):
            break
        goals.append(pose(ref))
    env = start(level)
    env.load_state(changed)
    probes = 0
    prefix = b""
    phase = 1
    while probes < PROBE_LIMIT and len(prefix) < len(goals) + SLACK + 4 and phase < len(goals):
        state = env.save_state()
        if pose(env).distance(goals[phase]) < 0.9:
            b = plan[phase]
            probes += 1
            if advance(env, b):
                return prefix + bytes([b]), probes
            if phase + 1 < len(goals) and pose(env).distance(goals[phase + 1]) < 2.1:
                prefix += bytes([b])
                phase += 1
                continue
        node = Candidate(0.0, b"", phase, state, 0.0)
        best, extra, won = explore(env, node, len(prefix) + 1, plan, goals, PROBE_LIMIT - probes, level)
        probes += extra
        if not best:
            break
        prefix += best.controls
        if won:
            return prefix, probes
        phase = best.phase
        env.load_state(best.state)
        if best.score > 150:
            break
    return prefix + plan[phase:], probes
