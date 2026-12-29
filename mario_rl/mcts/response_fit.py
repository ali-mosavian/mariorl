"""Search for short corrections that rejoin a policy forecast at launch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.mcts.forecast import Motion
from mario_rl.mcts.forecast import motion
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import buttons
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import end_state
from mario_rl.models.level_policy import BLOCKS
from mario_rl.models.level_policy import INVENTORY
from mario_rl.models.level_policy import MOTION
from mario_rl.models.level_policy import OBJECTS
from mario_rl.models.level_policy import PLAYER
from mario_rl.models.reaction import MOTION_FIELDS
from mario_rl.training.interventions import Level

BACKGROUND = tuple(
    i for i in (*PLAYER, *OBJECTS, *MOTION, *INVENTORY, *range(BLOCKS.start, BLOCKS.stop)) if i not in MOTION_FIELDS
)


@dataclass(slots=True, frozen=True)
class Opening:
    level: Level
    delay: int
    plan: bytes
    launch: int

    def before(self, lead: int) -> Any:
        env = start(self.level)
        if self.launch < lead or not idle(env, self.delay + FRAME_SKIP * (self.launch - lead)):
            raise ValueError("Invalid training wait")
        return env


def offset(case: Opening) -> int | None:
    env = case.before(12)
    initial = env.save_state()

    def trace(button: int) -> list[Motion]:
        env.load_state(initial)
        if advance(env, button) or not idle(env, 11 * FRAME_SKIP):
            return []
        rows = []
        for a in case.plan[case.launch : case.launch + 36]:
            rows.append(motion(env))
            if advance(env, a):
                break
        return rows

    goal, actual = trace(0), trace(1)
    drift = [s.x - t.x for s, t in zip(actual, goal, strict=False)]
    for i in range(1, len(drift) - 7):
        if len(set(drift[i : i + 7])) == 1 and actual[i].vx == goal[i].vx and abs(actual[i].vx) >= 24:
            return drift[0] - drift[i]
    return None


def rank(key: tuple, target: int) -> float:
    x, v = key[:2]
    return abs(x - target) + abs(v) * 60 + abs(x + v * 80 - target) * 0.8 + 20 * (key[3] != 1)


def positions(env: Any, initial: np.ndarray, action: int, goals: set[int]) -> dict[int, str]:
    env.load_state(initial)
    begin = motion(env)
    if not goals or advance(env, action):
        return {}
    active = [(b"", env.save_state())]
    success = {}
    visited = set()
    for _ in range(14):
        pending = {}
        for prefix, root in active:
            for a in (0, 7, 1, 6, 3):
                env.load_state(root)
                if advance(env, a):
                    continue
                m = motion(env)
                pos = m.x - begin.x
                if not min(goals | {0}) - 1800 <= pos <= max(goals | {0}) + 1800:
                    continue
                r = env.ram_buffer()
                key = (pos, m.vx, m.mode, m.facing, m.y, m.vy, int(r[0x45]), int(r[0x701]))
                if key in visited:
                    continue
                visited.add(key)
                path = prefix + bytes([a])
                if m.vx == m.mode == 0 and m.facing == r[0x45] == 1 and pos in goals:
                    success[pos] = buttons(path)
                    goals = goals - {pos}
                    if not goals:
                        return success
                pending[key] = (path, env.save_state())
        if not pending:
            break
        pool = {}
        for target in sorted(goals):
            for key in sorted(pending, key=lambda k, t=target: rank(k, t))[:28]:
                pool[key] = pending[key]
        active = list(pool.values())
    return success


def follow(env: Any, state: np.ndarray, controls: bytes) -> np.ndarray | None:
    env.load_state(state)
    rows = [env.ram_buffer().copy()]
    for a in controls:
        if advance(env, a):
            return None
        rows.append(env.ram_buffer().copy())
    return np.stack(rows)


def synchronize(
    env: Any, initial: np.ndarray, reference: np.ndarray, plan: bytes, forced: int, choices: list[str], lead: int
) -> dict | None:
    for tested, option in enumerate(dict.fromkeys(choices), 1):
        replacement = bytes([forced]) + decode(option)
        if len(replacement) > lead:
            continue
        actual = follow(env, initial, replacement + plan[len(replacement) :])
        if actual is None:
            continue
        delta = actual[:, MOTION_FIELDS].astype(np.int16) - reference[:, MOTION_FIELDS]
        changed = np.flatnonzero((delta != 0).any(1))
        other = np.flatnonzero((actual[:, BACKGROUND] != reference[:, BACKGROUND]).any(1))
        end = max(changed[-1] if changed.size else 0, other[-1] if other.size else 0)
        if end > len(plan) - 5:
            continue
        # A transient can finish before launch. Its length is then zero.
        offsets = delta[lead + 1 : end + 1].tolist()
        return {
            "transient": len(offsets),
            "player": offsets,
            "remaining": int((actual[-1] != reference[-1]).sum()),
            "other": len(other),
            "option": option,
            "alternatives": tested,
        }
    return None


def launch_controls(env: Any, state: np.ndarray, plan: bytes, goals: list[Motion]) -> bytes:
    active = [(b"", state)]
    best = (np.inf, b"")
    for i, goal in enumerate(goals):
        pool = {}
        for prefix, prior in active:
            for a in dict.fromkeys((plan[i], *range(len(BUTTONS)))):
                env.load_state(prior)
                if advance(env, a):
                    continue
                m = motion(env)
                if m in pool:
                    continue
                path = prefix + bytes([a])
                distance = m.distance(goal, 0)
                if distance < best[0]:
                    best = distance, path
                if distance == 0:
                    return path
                pool[m] = (distance, path, env.save_state())
        if not pool:
            break
        active = [(p, record) for v, p, record in sorted(pool.values(), key=lambda z: z[0])[:20]]
    return best[1]


def score(ref: np.ndarray, live: np.ndarray) -> tuple[float, int]:
    changes = np.flatnonzero((live[:, MOTION_FIELDS] != ref[:, MOTION_FIELDS]).any(1))
    end = int(changes[-1]) if changes.size else 0
    d = live.astype(np.int32) - ref
    xx = d[:, 0x6D] * 65536 + d[:, 0x86] * 256 + d[:, 0x400]
    yy = d[:, 0xB5] * 65536 + d[:, 0xCE] * 256 + d[:, 0x416]
    other = (live[-6:, BACKGROUND] != ref[-6:, BACKGROUND]).sum()
    penalty = np.minimum(120, abs(xx) / 256 + abs(yy) / 256)
    value = penalty[-6:].sum() * 30 + penalty.sum() + end * 0.3 + other * 0.5
    return float(value), end


def repair_launch(case: Opening, action: int, edges: list[str]) -> dict | None:
    lead = 20
    horizon = 64
    env = case.before(lead)
    state = env.save_state()
    plan = case.plan[case.launch :]
    reference = follow(env, state, bytes(lead) + plan[:horizon])
    if reference is None:
        return None
    goal = reference[lead:]
    env.load_state(state)
    if not idle(env, lead * FRAME_SKIP):
        return None
    goals = []
    for move in plan[:12]:
        if advance(env, move):
            return None
        goals.append(motion(env))
    env.load_state(state)
    if advance(env, action):
        return None
    post = env.save_state()
    best = []

    def attempt(option: bytes, prefix: bytes) -> None:
        env.load_state(post)
        if any(advance(env, a) for a in option) or not idle(env, FRAME_SKIP * (lead - 1 - len(option))):
            return
        origin = env.save_state()
        live = follow(env, origin, prefix + plan[len(prefix) : horizon])
        if live is not None:
            loss, end = score(goal, live)
            best.append((loss, option, prefix, end, origin, live))

    for code in edges:
        attempt(decode(code), b"")
    tested = set()
    winners = []

    def evaluate(n: int) -> None:
        best.sort(key=lambda r: r[0])
        for loss, option, pre, end, origin, live in best[:n]:
            if (option, pre) in tested:
                continue
            tested.add((option, pre))
            if end >= horizon and loss > 500:
                continue
            env.load_state(origin)
            if (
                not any(advance(env, b) for b in pre + plan[len(pre) :])
                or end_state(env, case.level, False)[0] != End.WIN
            ):
                continue
            d = live[:, MOTION_FIELDS].astype(np.int16) - goal[:, MOTION_FIELDS]
            winners.append(
                {
                    "option": buttons(option),
                    "launch": buttons(pre),
                    "transient": end,
                    "player": d[1 : end + 1].tolist(),
                    "score": loss,
                }
            )
            return

    evaluate(4)
    if not winners or winners[0]["transient"] == horizon:
        for _, option, _, _, origin, _ in best[:3]:
            patch = launch_controls(env, origin, plan, goals)
            if patch:
                attempt(option, patch)
        evaluate(8)
    return min(winners, key=lambda w: w["score"], default=None)
