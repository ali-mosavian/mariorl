"""Chained, goal-conditioned searches with verified immutable openings and full branch traces."""

from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass
from pathlib import Path

from frontier import LEFT_JUMP
from frontier import LEFT_RUN
from frontier import Frontier
from frontier import Point
from frontier import Search
from frontier import holds
from frontier import measure
from frontier import mixed

from mario_rl.outcomes import Result
from smb3.collect import Start
from smb3.collect import Trial
from smb3.collect import package
from smb3.episode import verify
from smb3.game import JUMP
from smb3.game import RUN
from smb3.game import UP
from smb3.game import A
from smb3.game import Console
from smb3.game import Signal
from smb3.moves import WIDTH
from smb3.observation import Scene
from smb3.policy import actor
from smb3.search import Node
from smb3.traces import Trace


@dataclass(frozen=True, slots=True)
class Goal:
    room: str = ""
    x: int = -1
    y: int = -1
    dx: int = 18
    dy: int = 30
    suit: int = 0
    star: int = 0
    switch: bool = False
    enter: int = 0
    active: bool = False
    charged: int = 0
    flying: bool = False
    ground: bool = False
    missing: tuple[int, int, int] | None = None
    seeks_win: bool = False
    limit: int = 2400
    climb: bool = False
    boss: bool = False

    def score(self, g: Console, p: Point) -> bool:
        s = p.node.scene
        r = g.ram
        valid = not self.room or s.room.hex() == self.room
        dx = 0 if self.x < 0 else abs(s.x - self.x)
        dy = 0 if self.y < 0 else abs(s.y - self.y)
        score = -(dx + dy) / 13 if valid else -90
        changed = True
        if self.missing:
            x, y, tile = self.missing
            changed = g.cartridge()[(x // 16 * 27 + y) * 16 + x % 16] != tile
            score += 18 * changed
        power = r[0xED]
        switch, flight, charge = r[0x567], r[0x56E], r[0x3DD]
        if self.star:
            score += int(r[0x553]) / 12
            p.key += (int(r[0x553]) // 8,)
        if self.switch:
            score += 14 * bool(switch) + switch / 64
        if self.suit:
            score += min(power, self.suit) * 5
        if self.flying or self.charged:
            score += charge / 14 + flight / 15
        if self.enter:
            score += 6 * s.transit
        if self.seeks_win and s.target and not self.boss:
            score = p.merit + (45 if s.pickup else 0)
        elif self.seeks_win and s.target:
            tx, ty = s.target
            hp = sum(g.cartridge()[0x1CF6:0x1CFB])
            score = (
                90
                - min(hp, 50) * 1.5
                - (abs(tx - s.x) + abs(ty - (0 if s.pickup else 32) - s.y)) / 36
                + 0.0015 * len(p.pads)
                + (120 if s.pickup else 0)
            )
            p.key += (tx // 24, ty // 24, hp)
        p.key += (s.x // 12, s.y // 16, r[0xBD] // 28, r[0xCF] // 36, changed, switch // 48, flight // 32)
        p.merit = score - len(p.pads) / 2200
        return (
            valid
            and not self.seeks_win
            and dx <= self.dx
            and dy <= self.dy
            and changed
            and (not self.active or not s.transit)
            and (not self.ground or s.grounded)
            and int(r[0x553]) >= self.star
            and power >= self.suit
            and (not self.switch or bool(switch))
            and (not self.flying or bool(flight))
            and charge >= self.charged
            and (not self.enter or s.transit)
        )


class Queue(Frontier):
    def push(self, p: Point) -> None:
        self.points[p.key] = p
        i = next(self.ids)
        self.revisions[p.key] = i
        s = p.node.scene
        v = self.visits[p.key]
        place = (s.room.hex(), s.x // 64, s.y // 64)
        reward = 1.5 * (p.node.estimate or 0)
        values = (
            p.merit + reward - 1.6 * v,
            p.merit * 0.13 + reward - 2 * v - 0.09 * self.regions[place],
            -2 * v - len(p.pads) / 2000,
        )
        for q, value in zip(self.queues, values, strict=True):
            heapq.heappush(q, (-value - self.rng.random() * 1.5, i, p.key))


class Planner(Search):
    goal: Goal

    def proposals(self, parent: Node) -> list[bytes]:
        ordinary = super().proposals(parent)
        extra = []
        rng = self.rng
        s = parent.scene
        g = self.goal
        direction = (RUN, JUMP) if s.x < g.x else (LEFT_RUN, LEFT_JUMP)
        run, jump = direction
        if g.climb and self.start.key[5][0] >= 3 and g.enter == UP and g.y < s.y:
            rise = bytes([A, UP]) * 3
            adjust = rng.choice((run, jump, A))
            n = rng.randrange(1, 4)
            extra += [rise, bytes([jump, UP]) * 3, bytes([adjust]) * n + rise[n:], bytes([A, run, A, UP, A, UP])]
        if g.enter and abs(s.x - g.x) < 108:
            extra.extend((holds(g.enter), mixed(rng, rng.choice([run, jump, A]), g.enter)))
        if g.flying or g.charged:
            extra.extend((holds(run), bytes([JUMP, RUN]) * 3, bytes([JUMP, LEFT_RUN]) * 3))
        if g.x >= 0 and rng.random() < 0.65:
            extra.extend((holds(run), mixed(rng, run, jump)))
        return list(dict.fromkeys([b""] + extra + ordinary))[:WIDTH]

    def edge(self, parent: Node, data: bytes, pads: bytes, signal: Signal) -> Node:
        child = super().edge(parent, data, pads, signal)
        if child.terminal is None and self.goal.score(self.game, self.new[-1]):
            self.hits.append(self.new[-1])
        return child


def opening(game: Console, level: Start, path: str, seek: int, depth: int) -> list[Point]:
    game.load(level.state)
    pads = Path(path).read_bytes() if path else b""
    if seek:
        pads = pads[:seek]
    assert len(pads) % 4 == 0
    start = max(0, len(pads) - depth)
    assert start % 4 == 0
    game.replay(pads[:start])
    result = []
    cursor = start
    while True:
        assert not game.signal()
        result.append(
            measure(game, Node(game.save(), Scene.read(game), pads[cursor - 1] if cursor else 0), pads[:cursor])
        )
        if cursor == len(pads):
            return result
        game.replay(pads[cursor : cursor + 12])
        cursor = min(cursor + 12, len(pads))


def description(p: Point) -> str:
    s = p.node.scene
    return f"{s.room.hex()} {s.x},{s.y}{'*' if s.transit else ''} turn={len(p.pads)} suit={p.key[5][0]} score={p.merit:.1f}"


def solve(level: Start, path: Path, out: Path, index: int, seed: int, spec: dict, sims: int) -> dict:
    began = time.monotonic()
    g = Console()
    assert g.env.jit_active
    rng = random.Random(seed)
    trace = Trace()
    task = Planner(g, level.course, rng, trace, actor(path), None)
    base = opening(g, level, spec.get("path", ""), spec.get("stop", 0), spec.get("depth", 0))
    name = level.course.name
    active = None
    plans = 0
    won = False
    live = extra = b""
    # Rebuild missing prerequisites without changing downstream goal numbers.
    approach = spec.get("approach", [])
    for j, config in enumerate(approach + spec["goals"], start=-len(approach)):
        goal = task.goal = Goal(**config, climb=spec.get("climb", False), boss=spec.get("boss", False))
        task.waypoint = None if goal.x < 0 else (goal.room, goal.x, goal.y)
        task.hits = []
        queue = Queue(rng)
        for point in base:
            g.restore(point.node.snapshot)
            entry = measure(g, point.node, point.pads)
            if goal.score(g, entry):
                task.hits.append(entry)
            queue.remember(entry)
        for i in range(goal.limit):
            if task.hits:
                break
            plans += 1
            pads = task.expand(queue.choose(), queue, sims)
            if pads:
                won, extra, live = verify(level.state, level.course, pads, g.save())
                assert won
                (out / f"{name}.{seed}.buttons").write_bytes(pads)
                (out / f"{name}.{seed}.samples").write_bytes(live)
                break
            if (i + 1) % 500 == 0:
                print(
                    name,
                    seed,
                    j,
                    i + 1,
                    len(queue.points),
                    description(max(queue.points.values(), key=lambda p: p.merit)),
                    flush=True,
                )
        if won:
            break
        reached = bool(task.hits)
        pool = task.hits if reached else queue.points.values()
        active = max(pool, key=lambda p: p.merit)
        (out / f"{name}.{seed}.{j:02}.route").write_bytes(active.pads)
        print("PASS" if reached else "STOP", name, seed, j, i, description(active), flush=True)
        if not reached:
            break
        base = task.hits
    trial = Trial(index, seed, 0, 16000, sims)
    row, data = package(level, trial, trace, Result.WIN if won else Result.CUTOFF, live, len(extra))
    (out / "traces" / f"{index}.z").write_bytes(data)
    row.update(plans=plans, stage=j, elapsed=time.monotonic() - began)
    print("END", name, seed, row["result"], row["frames"], plans, j, flush=True)
    return row
