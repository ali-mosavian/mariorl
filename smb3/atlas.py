"""Generate independent small-Mario starts by selecting a world and a map cell before entry."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from .collect import Start
from .game import ENCOUNTER
from .game import START
from .game import Console
from .overworld import HAND
from .overworld import MAP_OBJECT_IDS
from .overworld import MAP_WIDTH
from .overworld import NUMBERED
from .overworld import PANELS
from .overworld import PYRAMID
from .overworld import ROADS
from .overworld import Cell
from .overworld import Course
from .overworld import begin
from .overworld import location
from .overworld import objects
from .overworld import panel
from .overworld import ready

WORLDS = range(1, 9)
OPPONENTS = (3, 4, 5, 6, 7, 0xD, 0xE, 0xF)


def settle(game: Console) -> None:
    r = game.ram
    for _ in range(900):
        game.step(0)
        if ready(r) and not r[0x710]:
            game.step(0)
        if r[0x729] == ENCOUNTER or (ready(r) and not r[0x710]):
            return
    raise RuntimeError(f"Map did not settle in World {game.world}")


def world_map(game: Console, world: int) -> np.ndarray:
    if world not in WORLDS:
        raise ValueError(f"Invalid world {world}")
    r = game.ram
    for i in range(1200):
        # The title resets the world more than once, before populating the map objects.
        if r[0x736] and not (r[0x79] or r[0x728] or r[0x729]):
            r[0x727] = world - 1
        game.step(START if i and i % 30 == 0 else 0)
        if r[0x7F] == 32 and game.cartridge()[MAP_OBJECT_IDS] == 1:
            if game.world != world:
                raise RuntimeError(f"Entered World {game.world} instead of {world}")
            initial = game.save()
            settle(game)
            return initial
    raise RuntimeError(f"Did not load World {world}")


def playable(bank: bytes, cell: Cell, tile: int) -> bool:
    x, y = cell
    if tile == PYRAMID:
        # Decorative pyramids do not connect to a road along its direction of travel.
        return any(panel(bank, (x + dx, y + dy)) in road for _, dx, dy, road in ROADS)
    if tile == HAND:
        # A continuous strip alternates playable traps and connecting road tiles.
        left = x
        while panel(bank, (left - 1, y)) == HAND:
            left -= 1
        return (x - left) % 2 == 0
    return tile in NUMBERED or tile in PANELS


def courses(world: int, bank: bytes) -> Iterator[Course]:
    entries = []
    for x in range(MAP_WIDTH):
        for y in range(12):
            cell = x, y
            tile = panel(bank, cell)
            if playable(bank, cell, tile):
                entries.append(Course(world, cell, tile))
    for slot, kind, cell in objects(bank):
        if kind in OPPONENTS:
            entries.append(Course(world, cell, panel(bank, cell), slot))
    totals = Counter(c.name for c in entries)
    seen = Counter()
    for course in sorted(entries, key=lambda c: c.cell):
        seen[course.name] += 1
        yield replace(course, ordinal=seen[course.name]) if totals[course.name] > 1 else course


def select(game: Console, course: Course) -> Start:
    x, y = course.cell
    page, column = divmod(x, 16)
    r = game.ram
    r[0x75], r[0x77], r[0x79] = y * 16, page, column * 16
    r[0x722], r[0x724] = 0, page
    settle(game)
    if location(r) != course.cell or (r[0x729] != ENCOUNTER and r[0xE5] != course.tile):
        raise RuntimeError(f"Unexpected map position for {course.name}")
    begin(game, course, bytearray())
    entered = game.cartridge()[0x1976:0x197C:2]
    if entered != bytes((y * 16, page, column * 16)) or (r[0x729] == ENCOUNTER) != (course.encounter is not None):
        raise RuntimeError(f"Wrong stage entered for {course.name}")
    return Start(course, game.save().tobytes())


def starts(worlds: Iterable[int] = WORLDS, *, render: bool = False) -> list[Start]:
    catalog = []
    for world in worlds:
        game = Console(render=render)
        initial = world_map(game, world)
        for course in courses(world, game.cartridge()):
            game.restore(initial)
            catalog.append(select(game, course))
    return catalog
