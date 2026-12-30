"""Longer UCT repairs. The level-specific heuristics are only used by the teacher."""

from __future__ import annotations

import math
import random
from enum import IntEnum

import numpy as np

from .game import LEVELS
from .game import Game
from .game import Level
from .game import advance
from .game import position
from .game import power_on
from .game import start
from .search import Node
from .search import burst
from .search import pipe_entrance
from .trajectories import Snapshot
from .trajectories import Trace


class Route(IntEnum):
    CLOCK = -1
    LEGACY_CLOCK = 0
    ESCAPE = 1
    RUN = 2
    MAZE = 3
    TURNS = 4
    EXIT = 5
    PIPE = 6
    SWIM = 7
    FINAL = 8


# Base seeds, simulation limits and how many decisions to retain from the best previous branch.
PLANS = {
    Route.ESCAPE: (307, 900, {}),
    Route.RUN: (510, 2400, {}),
    Route.MAZE: (83, 4000, {}),
    Route.TURNS: (1001, 3000, {(4, 4): 108, (8, 4): 185}),
    Route.EXIT: (45, 2800, {(4, 2): 265, (7, 4): 140}),
    Route.PIPE: (713, 2700, {(8, 4): 298}),
    Route.SWIM: (113, 2700, {(8, 4): 385}),
    Route.FINAL: (98, 2700, {(8, 4): 453}),
}


def routes(level: Level) -> tuple[Route, ...]:
    match level:
        case (1, 2) | (1, 3) | (4, 3) | (5, 3):
            return (Route.ESCAPE,)
        case (3, 4) | (6, 3) | (8, 1):
            return (Route.RUN,)
        case (4, 2):
            return Route.TURNS, Route.EXIT
        case (4, 4):
            return Route.MAZE, Route.TURNS
        case (7, 4):
            return Route.MAZE, Route.EXIT
        case (8, 4):
            return Route.MAZE, Route.TURNS, Route.PIPE, Route.SWIM, Route.FINAL
    raise ValueError(f"No additional route for {level}")


def progress(level: Level, s: Snapshot, route: Route) -> float:
    x = float(s.x)
    y = 255 - int(s.ram[0xCE])
    if route == Route.ESCAPE:
        if s.room == (1, 5):
            return x + 750
        if s.room == (0, 2):
            return x + 3800
        return x
    # Raw x rewards walking over exits and looping in the castle mazes.
    if s.room == (1, 5) and (level in ((1, 2), (4, 2)) or (route == Route.CLOCK and level in ((2, 2), (7, 2)))):
        return x + 750
    if level in ((1, 2), (4, 2)):
        end = 2646 if level == (1, 2) else 2980
        if x > 750 and s.ram[0xB5] == 0 and (route != Route.TURNS or x < 2900):
            return 350
        if x > end - 140:
            return end - abs(x - end) - 0.75 * abs(y - 127)
    if level == (4, 4):
        if 330 <= x <= 1000 and y < 170:
            return x - 250
        if route == Route.MAZE:
            if 1420 < x <= 1690:
                x = 1690 - abs(x - 1545) - abs(y - 90) * 2
            if 1600 < x <= 2100 and y > 112:
                x -= 370
            return x
        if 1430 < x < 2070:
            if y > 140:
                return 1610 - abs(x - 1580) - 0.5 * abs(y - 180)
            if y > 100:
                return 1830 - abs(x - 1515) - abs(y - 127)
            return x + 500
        if x >= 2070:
            return x + 500
    if level == (7, 4):
        if route != Route.MAZE and s.ram[0x6D9] < s.ram[0x6DA]:
            return 128 if route == Route.EXIT else 0
        if route <= Route.LEGACY_CLOCK:
            return x
        if 400 <= x < 800 and y > 120:
            return x - 220
        if 900 <= x < 1080 and not 105 <= y <= 145:
            return x - 180
        if 1160 <= x < 1490 and y < 170:
            return x - 240
        if route == Route.MAZE:
            if 1880 <= x <= 2020 and y > 125:
                return x - 250
            if 2060 <= x < 2150 and not 105 <= y <= 170:
                return x - 210
            if 2180 <= x <= 2520 and y < 160:
                return x - 350
        else:
            if 1715 <= x <= 1830 and y < 170:
                return x - 245
            if 1990 <= x <= 2100 and not 110 <= y <= 165:
                return x - 240
            if 2200 <= x <= 2430 and y < 155:
                return x - 230
    if level == (8, 4):
        if s.room == (0, 2):
            return 3800 + x - (abs(y - 212) * 1.1 if route == Route.SWIM and x < 600 else 0)
        if x >= 4000:
            return x + 1300
        if x >= 3000:
            if route in (Route.MAZE, Route.TURNS):
                return 3654 - abs(x - 3654) - abs(y - 156) * 0.45
            bonus = 100 if route >= Route.PIPE and 3640 <= x <= 3670 and 150 <= y < 175 else 0
            return 3654 - abs(x - 3654) - abs(y - 156) * 0.55 + bonus
        if x >= 1400:
            if route == Route.MAZE:
                return 2438 - abs(x - 2438) - abs(y - 190) * 0.45
            bonus = 95 if route >= Route.TURNS and 2410 <= x <= 2457 and y >= 171 else 0
            return 2490 - abs(x - 2438) - abs(y - 191) * 0.9 + bonus
        if s.ram[0x750] == 0xE5 and x < 1000:
            return 1470 - abs(280 - x) - abs(y - 156) * 0.45
    return x


def expand(env: Game, trace: Trace, n: Node, rng: random.Random, route: Route) -> Node:
    env.load_state(n.snap.state)
    ram = env.ram_buffer()
    actions = bytearray(n.snap.actions)
    level = trace.level
    castle = level in ((4, 4), (7, 4), (8, 4))
    technical = castle and (route > Route.LEGACY_CLOCK or ram[0x74E] != 0)
    match route:
        case Route.ESCAPE | Route.FINAL:
            length = rng.randint(5, 14)
        case Route.RUN:
            length = rng.randint(3, 14)
        case Route.MAZE:
            length = rng.randint(4, 11)
        case _:
            length = rng.randint(2, 9) if technical else rng.randint(4, 13)
    edge = trace.edge(n.edge, n.snap)
    action = repeat = 0
    for i in range(length + 72):
        if i >= length and env.player_state == 8:
            break
        if not repeat:
            action, repeat = burst(ram, rng, actions[-1] if actions else 0)
            if technical and route != Route.MAZE and (route < Route.PIPE or ram[0x74E] != 0) and rng.random() < 0.33:
                action = rng.choice((1, 0, 6, 6, 3, 3, 3, 2, 2, 2, 5))
                repeat = rng.randint(1, 6)
        repeat -= 1
        button = action
        x = position(env)
        if route >= Route.SWIM and ram[0x74E] == 0:
            swim = env.y_pos < 205 if route == Route.SWIM else env.y_pos < 195 and (x < 560 or x > 830)
            if swim and rng.random() < 0.3:
                button = 3 if actions[-1] in (2, 4, 5) else 4
        if level == (4, 2) and route == Route.EXIT and x > 2910 and rng.random() < 0.35:
            action = button = 3
            repeat = rng.randint(1, 8)
        if level == (4, 4):
            if route == Route.MAZE and 1440 < x < 1586 and rng.random() < 0.12:
                action = button = 6
                repeat = rng.randint(2, 7)
            if route == Route.TURNS and 1530 < x < 1610 and env.y_pos >= 112 and rng.random() < 0.21:
                action = button = 6
                repeat = rng.randint(2, 8)
        if level == (8, 4):
            pipe = pipe_entrance(env, ram) or (
                route >= Route.PIPE and 3640 <= x <= 3660 and env.y_pos >= 154 and ram[0x1D] == 0
            )
            if pipe and rng.random() < 0.9 and (route <= Route.LEGACY_CLOCK or x > 2260 or ram[0x750] == 0xE5):
                button = 7
            adjust = 2350 < x < 2450 or (route >= Route.PIPE and 3560 < x < 3660)
            if route >= Route.TURNS and adjust and rng.random() < 0.16 and button != 7:
                action = button = rng.choice((0, 5, 6))
                repeat = rng.randint(1, 5)
        if env.player_state != 8:
            button = 0
        actions.append(button)
        if trace.step(env, ram, button):
            break
    child = Node(Snapshot.take(env, bytes(actions), level), edge, n)
    n.children[len(n.children)] = child
    return child


def select(node: Node, route: Route) -> Node:
    while node.children:
        width = int(math.log2(node.visits))
        if route == Route.ESCAPE:
            width = min(20, 1 + width)
            penalty = 0.25
        else:
            width = min(48, 2 + width + int(math.sqrt(node.stale) / 4))
            penalty = 0.33
        if len(node.children) < width:
            break
        active = [c for c in node.children.values() if not c.snap.done]
        if not active:
            break
        log_n = np.log(node.visits)

        def value(child: Node, log_n: float = log_n, penalty: float = penalty) -> float:
            ucb = child.mean + 5.5 * float(np.sqrt(log_n / child.visits))
            return 0.8 * child.peak + 0.2 * ucb - penalty * math.log1p(child.stale)

        node = max(active, key=value)
    return node


def can_resume(env: Game, route: Route) -> bool:
    return env.player_state == 8 and (route != Route.CLOCK or env.y_pos >= 16)


def grow(env: Game, trace: Trace, anchor: Snapshot, route: Route, seed: int, budget: int, scale: int) -> Snapshot:
    rng = random.Random(seed)
    root = Node(anchor, trace.root(anchor))
    best = anchor
    peak = progress(trace.level, anchor, route) if route <= Route.LEGACY_CLOCK else -1
    for _ in range(budget):
        node = select(root, route)
        for _ in range(2):
            node = expand(env, trace, node, rng, route)
            s = node.snap
            score = progress(trace.level, s, route)
            if route <= Route.LEGACY_CLOCK:
                if not s.done and score > peak and (route == Route.LEGACY_CLOCK or can_resume(env, route)):
                    peak, best = score, s
            else:
                metric = s.x if route < Route.PIPE else (score - 220 * s.done) / scale
                if metric > peak:
                    peak, best = metric, s
            if s.done:
                break
        value = score / scale
        if s.won:
            value = 600.0
        elif s.done:
            value = progress(trace.level, node.parent.snap, route) / scale - 0.85
        node.backup(value)
        trace.finish(node.edge, anchor, s, value)
        if s.won:
            return s
    return best


def rescue(level: Level, trace: Trace) -> bytes:
    env = start(level)
    initial = env.save_state()
    actions = b""
    for route in routes(level):
        base, limit, keep = PLANS[route]
        prefix = actions[: keep.get(level, 0)]
        env.load_state(initial)
        for action in prefix:
            if advance(env, action):
                raise RuntimeError(f"Bad prefix for {level}")
        root = Snapshot.take(env, prefix, level)
        best = grow(env, trace, root, route, base + LEVELS.index(level), limit, 26 if route == Route.FINAL else 128)
        if best.won:
            return best.actions
        actions = best.actions
    raise RuntimeError(f"Exhausted rescue search for {level}")


def repair(trace: Trace, initial: Snapshot, prior: bytes, seed: int, budget: int, route: Route = Route.CLOCK) -> bytes:
    env = power_on()
    env.load_state(initial.state)
    level = trace.level
    prefix = bytearray()
    anchors = [initial]
    for action in prior:
        prefix.append(action)
        if advance(env, action) or (env.world, env.stage) != level:
            if Snapshot.take(env, bytes(prefix), level).won:
                return bytes(prefix)
            break
        if can_resume(env, route) and len(prefix) % 8 == 0:
            anchors.append(Snapshot.take(env, bytes(prefix), level))
    if prior:
        anchors = [s for s in anchors if not s.actions or len(s.actions) + 22 < len(prefix)]
    used = attempt = 0
    best_length = -1
    best_progress = -math.inf
    while used < budget:
        anchor = anchors[-1]
        scale = (36, 76, 24)[attempt % 3]
        count = min(900, budget - used)
        best = grow(env, trace, anchor, route, seed + attempt * 701, count, scale)
        if best.won:
            return best.actions
        used += count
        score = progress(level, best, route)
        if (
            score > best_progress
            and len(best.actions) >= best_length + 4
            and len(best.actions) > len(anchor.actions) + 20
        ):
            best_length = len(best.actions)
            best_progress = score
            env.load_state(anchor.state)
            for i, action in enumerate(best.actions[len(anchor.actions) : -15], len(anchor.actions) + 1):
                advance(env, action)
                if i % 10 == 0 and can_resume(env, route):
                    anchors.append(Snapshot.take(env, best.actions[:i], level))
        elif len(anchors) > 1:
            anchors = anchors[: max(1, len(anchors) - 2 - attempt % 4)]
        attempt += 1
    return b""
