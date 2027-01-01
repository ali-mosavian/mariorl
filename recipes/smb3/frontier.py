"""Explore a spatial archive with short native MCTS searches, retaining every rollout."""

from __future__ import annotations

import heapq
import itertools
import random
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum

from smb3.game import DOWN
from smb3.game import JUMP
from smb3.game import LEFT
from smb3.game import RIGHT
from smb3.game import RUN
from smb3.game import UP
from smb3.game import A
from smb3.game import B
from smb3.game import Console
from smb3.game import Signal
from smb3.moves import CHUNK
from smb3.moves import WIDTH
from smb3.search import Node
from smb3.search import Rollouts


class Curriculum(IntEnum):
    SPACE = 1
    ROOMS = 2
    MOVEMENT = 3
    WAYPOINTS = 4
    TIMERS = 5
    FLIGHT = 6


type Waypoint = tuple[str, int, int]

LEFT_RUN = LEFT | B
LEFT_JUMP = LEFT | A


def holds(button: int) -> bytes:
    return bytes([button]) * CHUNK


def mixed(rng: random.Random, *buttons: int) -> bytes:
    cuts = [0, *sorted(rng.sample(range(1, CHUNK), len(buttons) - 1)), CHUNK]
    return b"".join(bytes([pad]) * (cuts[i + 1] - cuts[i]) for i, pad in enumerate(buttons))


@dataclass(slots=True)
class Point:
    node: Node
    pads: bytes
    vertical: bool
    water: bool
    key: tuple
    merit: float


def measure(
    game: Console, node: Node, pads: bytes, waypoint: Waypoint | None = None, phase: Curriculum = Curriculum.FLIGHT
) -> Point:
    s = node.scene
    r = game.ram
    vertical = bool(r[0x3EF])
    water = bool(r[0x575])
    power = r[0xED]
    active = (power, bool(r[0x6A4]), bool(r[0x567]), bool(r[0x553]), bool(r[0x56E]))
    x, y = s.x, s.y if s.y < 65000 or phase < Curriculum.TIMERS else s.y - 65536
    fight = ()
    score = 0.0
    if s.target:
        fight = (s.pickup, tuple(game.cartridge()[0x1CF6:0x1CFB]))
        score = (
            15 * s.pickup
            - min(16 if phase >= Curriculum.WAYPOINTS else 8, sum(fight[1])) * 4
            - (abs(s.target[0] - x) + abs(s.target[1] - 32 - y)) / 64
        )
    key = (
        s.room,
        x // 32,
        y // 32,
        s.scroll // 48 if s.automatic else 0,
        s.transit,
        active,
        fight,
        s.grounded,
    )
    if phase >= Curriculum.MOVEMENT:
        timed = s.transit or (s.target and phase >= Curriculum.WAYPOINTS)
        key += ((len(pads) // 24) % 15 if timed else int(r[0xCF] > 127), r[0x3DD] // 32 if power >= 3 else 0)
    if s.target and phase >= Curriculum.ROOMS:
        score += min(19, len(pads) / 500)
    elif s.automatic:
        score += s.scroll / 40 - abs(x - s.scroll - 144) / 160
    elif vertical:
        score += (1800 - y) / 24 if phase >= Curriculum.MOVEMENT else -y / (23 if phase >= Curriculum.ROOMS else 48)
    elif not s.target:
        score += x / 48
    if phase < Curriculum.MOVEMENT:
        score += 1.5 * min(power, 3) + 0.7 * s.grounded + 0.6 * bool(r[0x6A4])
    else:
        score += (
            3 * bool(r[0x56E])
            + 0.06 * r[0x3DD] * (power >= 3)
            + 2.5 * min(power, 3)
            + 0.7 * s.grounded
            + 0.6 * bool(r[0x6A4])
        )
    if waypoint and waypoint[0] == s.room.hex() and not s.target:
        _, tx, ty = waypoint
        distance = abs(x - tx) + abs(y - ty)
        score = (
            -distance / 14
            + min(power, 3) * 0.45
            + bool(r[0x553])
            + s.transit * (2 if phase >= Curriculum.FLIGHT else 8)
        )
        if distance < 160:
            key += (x // 8, y // 12, r[0xBD] // 24, r[0xCF] // 24)
    stars = r[0x553]
    if stars and phase >= Curriculum.TIMERS:
        key += (stars // 8,)
        score += stars * 0.095
    if phase >= Curriculum.TIMERS and waypoint and waypoint[0] == s.room.hex() and s.target:
        _, tx, ty = waypoint
        score = -abs(x - tx) / 40 - abs(y - ty) / 120 + min(len(pads), 10400) / 110 + 0.6 * power
        key += (s.target[0] // 24, s.target[1] // 24, r[0x78D], r[0x5F3])
    if phase >= Curriculum.FLIGHT and r[0x567]:
        score += 12 + r[0x567] / 64
        key += (r[0x567] // 16,)
    if phase >= Curriculum.FLIGHT and power >= 3:
        score += 6 + bool(r[0x6A4]) * 6
        key += (r[0x517] // 4, r[0x56E] // 24, s.x // 8, s.y // 16)
    score -= len(pads) / 5000
    return Point(node, pads, vertical, water, key, score)


class Frontier:
    def __init__(self, rng: random.Random, phase: Curriculum = Curriculum.FLIGHT) -> None:
        self.phase = phase
        self.rng = rng
        self.points = {}
        self.visits = Counter()
        self.regions = Counter()
        self.queues = [[], [], []]
        self.ids = itertools.count()
        self.revisions = {}
        self.progress = {}
        self.origin = {}
        self.rank = {}

    def push(self, p: Point) -> None:
        self.points[p.key] = p
        i = next(self.ids)
        self.revisions[p.key] = i
        s = p.node.scene
        v = self.visits[p.key]
        merit = p.merit
        room = s.room.hex()
        self.progress[room] = max(self.progress.get(room, -1000), round(merit, 1))
        place = (room, s.x // 64, s.y // 64)
        if room not in self.origin:
            self.origin[room] = merit
            self.rank[room] = len(self.origin)
        room_weight = self.rank[room]
        phase = self.phase
        if phase == Curriculum.SPACE:
            reward = 3 * s.transit + 1.3 * (p.node.estimate or 0)
            values = (
                merit + reward - 3 * v,
                reward - 3 * v - 0.18 * self.regions[place],
                reward - 3 * v - len(p.pads) / 800.0,
            )
        else:
            if phase >= Curriculum.MOVEMENT and s.transit:
                if phase == Curriculum.MOVEMENT:
                    merit = 32 * room_weight + 18
                elif phase >= Curriculum.TIMERS and v:
                    merit -= 4
                else:
                    merit = 24 * room_weight + 10
            elif s.target:
                merit += 100 if phase < Curriculum.WAYPOINTS else (250 if phase == Curriculum.WAYPOINTS else 8)
            elif phase == Curriculum.ROOMS:
                merit = merit - self.origin[room] + 22 * room_weight
            else:
                merit = (
                    merit + 24 * room_weight
                    if p.vertical or s.automatic
                    else merit - self.origin[room] + 23 * room_weight
                )
            transit = 3 if phase == Curriculum.ROOMS else 6
            reward = transit * s.transit + 1.3 * (p.node.estimate or 0) + 1.2 * room_weight
            values = (
                merit + reward - 2 * v,
                reward - 2 * v - 0.22 * self.regions[place],
                -2 * v - len(p.pads) / 1400.0,
            )
        for q, value in zip(self.queues, values, strict=True):
            heapq.heappush(q, (-value - self.rng.random() * 2, i, p.key))

    def remember(self, p: Point) -> None:
        s = p.node.scene
        if not s.transit and (s.x >= 4096 or s.y >= (4096 if p.vertical else 440)):
            return
        prev = self.points.get(p.key)
        if (
            prev is None
            or (p.merit > prev.merit + 0.22 and len(p.pads) < len(prev.pads) + 120)
            or self.rng.random() < 0.025
        ):
            self.push(p)

    def choose(self) -> Point:
        q = self.rng.choices(self.queues, [6, 3, 1])[0]
        while q:
            _, i, key = heapq.heappop(q)
            if i != self.revisions.get(key):
                continue
            p = self.points[key]
            if len(p.pads) > 15000:
                del self.revisions[key]
                continue
            s = p.node.scene
            self.visits[key] += 1
            self.regions[(s.room.hex(), s.x // 64, s.y // 64)] += 1
            self.push(p)
            return p
        raise RuntimeError("No searchable archive state")


class Search(Rollouts):
    phase = Curriculum.FLIGHT
    waypoint: Waypoint | None = None

    def proposals(self, parent: Node) -> list[bytes]:
        rng = self.rng
        s = parent.scene
        phase = self.phase
        run, jump = RUN, JUMP
        reverse = (
            (0.27 if self.start.vertical else 0.11)
            if phase == Curriculum.SPACE
            else (0.43 if self.start.vertical else 0.16)
        )
        if s.target and s.target[0] < s.x or rng.random() < reverse:
            run, jump = LEFT_RUN, LEFT_JUMP
        moves = [b"", holds(run), holds(jump), mixed(rng, run, jump), mixed(rng, jump, run)]
        if parent.previous & A and s.grounded:
            moves.insert(2, holds(run)[:1] + holds(jump)[1:])
        if self.start.water or self.start.vertical or rng.random() < 0.3:
            moves.insert(2, mixed(rng, run, jump, run))
        more = [
            holds(A),
            holds(0),
            holds(RIGHT),
            holds(LEFT_RUN),
            holds(LEFT_JUMP),
            mixed(rng, A, UP),
            holds(UP),
            holds(DOWN),
            mixed(rng, run, DOWN),
        ]
        if phase >= Curriculum.ROOMS:
            more.extend([mixed(rng, A, JUMP), mixed(rng, LEFT_JUMP, JUMP), mixed(rng, JUMP, UP), mixed(rng, run, UP)])
        rng.shuffle(more)
        moves = list(dict.fromkeys(moves))
        head = moves[:1]
        other = moves[1:] + more[:5]
        rng.shuffle(other)
        if self.waypoint and self.waypoint[0] == s.room.hex():
            _, tx, _ = self.waypoint
            dx = tx - s.x
            move, leap = (RUN, JUMP) if dx > 0 else (LEFT_RUN, LEFT_JUMP)
            align = rng.choice((UP, DOWN)) if phase >= Curriculum.TIMERS else UP
            if abs(dx) < 96:
                head.extend([holds(align), mixed(rng, rng.choice([A, leap, move]), align)])
                if rng.random() < 0.45:
                    head.append(mixed(rng, move, leap, align))
            if rng.random() < 0.7:
                head.append(rng.choice((holds(leap), mixed(rng, move, leap), holds(move))))
        if self.start.water and phase >= Curriculum.TIMERS:
            head.extend([mixed(rng, run, jump, run), bytes([jump, run, run]) * 2])
        if self.start.key[5][0] >= 3 and phase >= Curriculum.MOVEMENT:
            if phase >= Curriculum.FLIGHT and rng.random() < 0.7:
                head.insert(
                    1,
                    rng.choice(
                        (
                            bytes([RIGHT, RUN]) * 3,
                            mixed(rng, RIGHT, RUN),
                            mixed(rng, A, RUN),
                            mixed(rng, A, JUMP),
                            mixed(rng, LEFT_JUMP, RUN),
                        )
                    ),
                )
            head.append(
                rng.choice((bytes([JUMP, RUN]) * 3, bytes([JUMP, JUMP, RUN]) * 2, bytes([LEFT_RUN, LEFT_JUMP]) * 3))
                if phase >= Curriculum.TIMERS
                else bytes([JUMP, RUN]) * 3
            )
        if self.start.vertical and phase >= Curriculum.MOVEMENT:
            head.append(
                rng.choice((mixed(rng, A, JUMP), mixed(rng, A, LEFT_JUMP), mixed(rng, JUMP, UP), holds(A), holds(UP)))
            )
        if rng.random() < (0.52 if phase >= Curriculum.MOVEMENT else 0.44):
            head.append(holds(rng.choice((UP, DOWN))))
        return list(dict.fromkeys(head + other + more))[:WIDTH]

    def edge(self, parent: Node, data: bytes, pads: bytes, signal: Signal) -> Node:
        child = super().edge(parent, data, pads, signal)
        if child.terminal is None:
            prefix = self.paths[parent.edge] + pads
            self.paths[child.edge] = prefix
            self.new.append(measure(self.game, child, prefix, self.waypoint, self.phase))
        return child

    def expand(self, point: Point, frontier: Frontier, simulations: int) -> bytes | None:
        self.start = point
        self.new = []
        self.paths = {-1: point.pads}
        anchor = point.node
        root = Node(anchor.snapshot, anchor.scene, anchor.previous)
        n = self.trace.counts["WIN"]
        winner, segments, _, counts = self.game.planner.plan(False, root, self, simulations, 0)
        self.trace.counts.update(counts)
        for p in self.new:
            frontier.remember(p)
        if self.trace.counts["WIN"] > n:
            self.game.restore(winner.snapshot)
            return point.pads + b"".join(segments)
        return None
