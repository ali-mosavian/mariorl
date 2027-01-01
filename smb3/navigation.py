"""Room-local objectives for the rewindable teacher. No map coordinates or routes."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .game import DOWN
from .game import JUMP
from .game import LEFT
from .game import RUN
from .game import UP
from .game import A
from .game import B
from .game import Console
from .moves import CHUNK
from .moves import WIDTH
from .moves import propose
from .observation import Scene
from .terrain import Field
from .terrain import tiles


@dataclass(frozen=True, slots=True)
class Entrance:
    x: int
    y: int
    pad: int
    overhead: bool = False

    def distance(self, scene: Scene) -> int:
        return abs(self.x - scene.x) + abs(self.y - scene.y)


def entrances(room: np.ndarray) -> Iterator[Entrance]:
    for row, col in np.argwhere(np.isin(room, (0x42, 0x43, 0xAD, 0xBD))):
        x, y = int(col), int(row)
        tile = room[y, x]
        above = room[y - 1, x] if y else -1
        if tile in (0x42, 0x43):
            if above != tile and y < 26 and room[y + 1, x] == tile and (y == 25 or room[y + 2, x] != tile):
                yield Entrance(16 * x, 16 * y, UP)
        elif x + 1 < room.shape[1] and room[y, x + 1] == tile + 1:
            # Mario's coordinates refer to the top left of his 16 by 32 box.
            overhead = bool(above == 0xBA)
            yield Entrance(16 * x + 8, 16 * y - (0 if overhead else 32), UP if overhead else DOWN, overhead)


type Region = tuple[bytes, int, int, int]


def region(scene: Scene) -> Region:
    return scene.room, scene.x // 48, scene.y // 48, scene.scroll // 96


@dataclass(frozen=True, slots=True)
class Focus:
    goal: Entrance | None
    visits: Counter[Region]
    vertical: bool
    swimming: bool
    field: Field | None

    def score(self, start: Scene, end: Scene, base: float) -> float:
        if end.transit or end.room != start.room or end.target:
            return base
        if self.goal:
            distance = self.goal.distance(end)
            gain = self.goal.distance(start) - distance
            base = 0.6 * math.tanh(gain / 80) + 0.3 / (1 + distance / 24)
        elif self.vertical:
            base = 0.85 * math.tanh((start.y - end.y) / 96)
        elif self.swimming:
            base = 0.8 * math.tanh((end.x - start.x) / 128)
        if self.field and not self.goal:
            before, after = self.field.at(start), self.field.at(end)
            if min(before, after) >= 0:
                base = 0.3 * base + 0.7 * math.tanh((before - after) / 7)
        return base - 0.19 * math.log1p(self.visits[region(end)])

    def proposals(self, scene: Scene, previous: int, rng: random.Random) -> list[bytes]:
        ordinary = propose(scene, previous, rng, guided=False)
        extra = []
        if self.goal:
            dx = self.goal.x - scene.x
            enter = bytes([self.goal.pad]) * CHUNK
            extra.append(enter)
            if self.goal.overhead:
                n = rng.randrange(1, CHUNK)
                extra.append(bytes([A]) * n + enter[n:])
            if abs(dx) > 4:
                n = min(CHUNK, max(1, abs(dx) // 12))
                move = RUN if dx > 0 else LEFT | B
                extra.append(bytes([move]) * n + enter[n:])
                extra.append(bytes([JUMP if dx > 0 else LEFT | A]) * CHUNK)
        elif self.swimming or self.vertical or self.visits[region(scene)] > 1:
            extra.append(bytes(RUN if i % 3 == 0 else JUMP for i in range(CHUNK)))
            extra.append(bytes([rng.choice((LEFT | A, LEFT | B, A))]) * CHUNK)
        return list(dict.fromkeys(extra + ordinary))[:WIDTH]


class Navigator:
    def __init__(self, *, detours: bool = True) -> None:
        self.visits: Counter[Region] = Counter()
        self.detours = detours
        self.fields: dict[bytes, Field] = {}
        self.rooms: dict[bytes, tuple[Entrance, ...]] = {}

    def focus(self, game: Console, scene: Scene) -> Focus:
        self.visits[region(scene)] += 1
        vertical = bool(game.ram[0x3EF])
        goal = None
        field = None
        if not (scene.transit or scene.target or vertical):
            if scene.room not in self.rooms:
                bank = game.cartridge()
                room = tiles(bank, scene.width)
                exits = self.rooms[scene.room] = tuple(entrances(room))
                if self.detours and not scene.automatic:
                    last = max(exits, key=lambda e: e.x, default=None)
                    end = None
                    if last and last.x >= scene.width - 320:
                        end = (last.x + 8) // 16, (last.y + 24) // 16
                    self.fields[scene.room] = Field.build(bank, room, end)
            field = self.fields.get(scene.room)
            nearby = (
                entry
                for entry in self.rooms[scene.room]
                if -180 <= entry.x - scene.x <= 224
                and (not scene.automatic or entry.x - scene.scroll < 240)
                and (entry.pad == UP or entry.x > scene.width - 400 or scene.width <= 512)
            )
            goal = min(nearby, key=lambda entry: entry.distance(scene), default=None)
        return Focus(goal, self.visits, vertical, bool(game.ram[0x575]), field)
