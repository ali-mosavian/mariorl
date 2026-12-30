"""Short-horizon PUCT. A proposal is a sequence of button presses, not a button."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from .game import LEVELS
from .game import Game
from .game import Level
from .game import position
from .game import start
from .policy import Policy
from .rewards import continuation
from .trajectories import Snapshot
from .trajectories import Trace
from .trajectories import moving

WIDTH = 7
DEPTH = 3
CHUNK = 10
SIMULATIONS = 16


def pipe_entrance(env: Game, ram: np.ndarray) -> bool:
    if env.player_state != 8 or ram[0x1D] != 0:
        return False
    row = int(ram[0xCE]) // 16
    if row >= 13:
        return False
    col = (position(env) + 8) // 16
    offset = 0x500 + (col // 16 % 2) * 208 + row * 16 + col % 16
    return ram[offset] in (0x10, 0x11)


def burst(ram: np.ndarray, rng: random.Random, previous: int) -> tuple[int, int]:
    if ram[0x74E] == 0:
        return rng.choice((3, 3, 3, 4, 4, 4, 2, 0, 5)), rng.randint(1, 6)
    if rng.random() < 0.1:
        return 3, rng.randint(10, 36)
    if rng.random() < 0.14:
        return rng.choice((0, 1, 2, 5, 6)), rng.randint(1, 6)
    if previous in (2, 4, 5) and rng.random() < 0.88:
        return 3, rng.randint(1, 5)
    if rng.random() < 0.75:
        return 4, rng.randint(3, 13)
    return 3, rng.randint(1, 7)


@dataclass(slots=True)
class Node:
    snap: Snapshot
    edge: int
    parent: Node | None = None
    children: dict[int, Node] = field(default_factory=dict)
    visits: int = 0
    total: float = 0
    peak: float = -math.inf
    stale: int = 0
    evaluation: float | None = None

    @property
    def mean(self) -> float:
        return self.total / self.visits

    def backup(self, score: float) -> None:
        current: Node | None = self
        while current is not None:
            current.total += score
            current.visits += 1
            if score > current.peak:
                current.peak = score
                current.stale = 0
            else:
                current.stale += 1
            current = current.parent


def chunk(env: Game, trace: Trace, parent: Node, policy: Policy | None, rng: random.Random) -> Node:
    env.load_state(parent.snap.state)
    ram = env.ram_buffer()
    actions = bytearray(parent.snap.actions)
    edge = trace.edge(parent.edge, parent.snap)
    action = repeat = 0
    for _ in range(CHUNK):
        if policy is not None:
            action = policy.action(ram, bytes(actions))
        else:
            if repeat == 0:
                action, repeat = burst(ram, rng, actions[-1] if actions else 0)
            repeat -= 1
            if pipe_entrance(env, ram) and rng.random() < 0.8:
                action = 7
            if env.player_state != 8:
                action = 0
        actions.append(action)
        if trace.step(env, ram, action):
            break
    return Node(Snapshot.take(env, bytes(actions), trace.level), edge, parent)


def reward(anchor: Snapshot, end: Snapshot) -> float:
    if end.done:
        return 1.0 if end.won else -1.0
    if end.room != anchor.room:
        return 0.8
    return math.tanh((end.x - anchor.x) / 200.0)


def plan_chunk(
    env: Game,
    trace: Trace,
    anchor: Snapshot,
    seed: int,
    turn: int,
    policy: Policy | None = None,
    stalled: int = 0,
    *,
    use_value: bool = False,
) -> Snapshot | None:
    if use_value and policy is None:
        raise ValueError("Value search requires a policy")
    root = Node(anchor, trace.root(anchor))
    rng = np.random.RandomState((seed * 65537 + turn) & 0xFFFFFFFF)
    probs = np.full(WIDTH, 1 / WIDTH)
    if policy is not None:
        probs *= 1 - 0.7
        probs[0] += 0.7
    cache: dict[tuple[int, ...], Node] = {}
    wins = []
    live = set()

    def follow(parent: Node, path: tuple[int, ...]) -> Node:
        if path not in cache:
            guide = policy if path[-1] == 0 else None
            cache[path] = chunk(env, trace, parent, guide, random.Random(f"{seed}/{turn}/{path}"))
        return cache[path]

    for _ in range(SIMULATIONS):
        node = root
        path = ()
        while len(node.children) == WIDTH and not node.snap.done:
            explore = 1.41 * math.sqrt(node.visits)
            slot = max(
                node.children,
                key=lambda k, n=node, e=explore: n.children[k].mean + e * probs[k] / (1 + n.children[k].visits),
            )
            path += (slot,)
            node = node.children[slot]
        if not node.snap.done and len(path) < DEPTH:
            mask = probs.copy()
            mask[list(node.children)] = 0
            slot = int(rng.choice(WIDTH, p=mask / mask.sum()))
            path += (slot,)
            node.children[slot] = follow(node, path)
            node = node.children[slot]
        end = node
        while len(path) < DEPTH and not end.snap.done:
            slot = 0 if policy is not None and not any(path) else int(rng.choice(WIDTH, p=probs))
            path += (slot,)
            end = follow(end, path)
            if policy is not None:
                trace.exploration["rollout_random" if slot else "rollout_policy"] += 1
        if use_value and not end.snap.done:
            if end.evaluation is None:
                leaf = end.snap
                estimate = policy.value(leaf.ram, leaf.actions)
                end.evaluation = continuation(estimate, leaf.x, len(leaf.actions) - len(anchor.actions))
                trace.exploration["value_evaluations"] += 1
            score = end.evaluation
            trace.exploration["value_backups"] += 1
        else:
            score = reward(anchor, end.snap)
        trace.finish(end.edge, anchor, end.snap, score)
        if policy is not None:
            trace.exploration["mixed_paths" if any(path) else "pure_policy_paths"] += 1
        node.backup(score)
        if end.snap.won:
            wins.append((path, end.snap))
        if not end.snap.done:
            live.add(path[0])
    if policy is not None:
        candidates = {child.snap.actions[len(anchor.actions) :] for child in root.children.values()}
        trace.exploration["plans"] += 1
        trace.exploration["distinct_sequences"] += len(candidates)
        trace.exploration["varied_first_button"] += len({c[0] for c in candidates}) > 1
    if wins:
        if policy is None:
            return wins[0][1]
        return min(wins, key=lambda pair: (any(pair[0]), len(pair[1].actions)))[1]
    if policy is not None:
        preview = cache.get((0,) * DEPTH)
        if preview is not None and not preview.snap.done:
            first = root.children[0].snap
            waiting = not any(first.actions[len(anchor.actions) :]) and len(anchor.actions) < 192
            if waiting or any(moving(anchor, cache[(0,) * depth].snap) for depth in range(1, DEPTH + 1)):
                return first
    choices = [n for k, n in root.children.items() if k in live]
    if not choices:
        return None
    if stalled >= 2 and policy is not None:
        return max(choices, key=lambda n: (n.mean, n.visits)).snap
    return max(choices, key=lambda n: (n.visits, n.mean)).snap


def explore(level: Level, trace: Trace) -> bytes:
    env = start(level)
    seed = 42 + LEVELS.index(level)
    route = [Snapshot.take(env, b"", level)]
    stalled = rewinds = 0
    for turn in range(4096 // SIMULATIONS):
        anchor = route[-1]
        result = plan_chunk(env, trace, anchor, seed, turn)
        if result is not None:
            if result.won:
                return result.actions
            route.append(result)
            stalled = 0 if result.room != anchor.room or result.x > anchor.x + 8 else stalled + 1
        if result is None or stalled >= 6:
            # Back up before the obstacle, not just into the blocked suffix.
            route = route[: max(1, len(route) - stalled - 2 - rewinds % 5)]
            rewinds += 1
            stalled = 0
    return b""
