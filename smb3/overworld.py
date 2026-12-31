"""Read the current map and walk its roads. No save states or route tables."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .game import DOWN
from .game import LEFT
from .game import RIGHT
from .game import START
from .game import UP
from .game import A
from .game import Console
from .game import Signal
from .game import word

type Cell = tuple[int, int]
NUMBERED = range(0x03, 0x0D)
FORTRESS = 0x67
CASTLE = 0xC9
ROADS = ((RIGHT, 1, 0, 0x45), (DOWN, 0, 1, 0x46), (UP, 0, -1, 0x46), (LEFT, -1, 0, 0x45))
MAP_CONTROL = 13
IN_STAGE = 3


@dataclass(frozen=True, slots=True)
class Course:
    world: int
    cell: Cell
    tile: int

    @property
    def name(self) -> str:
        match self.tile:
            case t if t in NUMBERED:
                return f"{self.world}-{t - NUMBERED.start + 1}"
            case t if t == FORTRESS:
                return f"{self.world}-fortress"
            case t if t == CASTLE:
                return f"{self.world}-airship"
            case _:
                raise ValueError(f"Unknown course panel {self.tile:#x}")


def location(r: memoryview) -> Cell:
    return word(r, 0x79, 0x77) // 16, r[0x75] // 16


def panel(bank: bytes, cell: Cell) -> int:
    x, y = cell
    if not (0 <= x < 16 and 0 <= y < 12):
        return -1
    # The visible world map follows one 15-row screen of padding.
    return bank[(15 + y) * 16 + x]


def route(bank: bytes, start: Cell) -> tuple[Cell, bytes]:
    queue = deque([(start, b"")])
    seen = {start}
    goals = []
    while queue:
        cell, path = queue.popleft()
        tile = panel(bank, cell)
        if tile in NUMBERED or tile in (FORTRESS, CASTLE):
            goals.append((tile, len(path), cell, path))
            continue
        x, y = cell
        for pad, dx, dy, road in ROADS:
            dest = x + 2 * dx, y + 2 * dy
            if dest not in seen and panel(bank, (x + dx, y + dy)) == road and panel(bank, dest) >= 0:
                seen.add(dest)
                queue.append((dest, path + bytes([pad])))
    if not goals:
        raise RuntimeError(f"No reachable course from {start}")
    _, _, goal, path = min(goals)
    return goal, path


def ready(r: memoryview) -> bool:
    return r[0x729] == MAP_CONTROL and r[0x728] == 0 and not r[0x7B]


def in_control(r: memoryview) -> bool:
    return r[0x728] == IN_STAGE and r[0x70A] != 0 and r[0x41B] == 2 and r[0x41D] == 0 and r[0xAB] != 0


def boot(game: Console) -> bytes:
    inputs = bytearray()
    for i in range(1200):
        pad = START if i and i % 30 == 0 else 0
        game.step(pad)
        inputs.append(pad)
        if ready(game.ram):
            game.step(0)
            return bytes(inputs) + b"\0"
    raise RuntimeError("Title did not reach the map")


def enter(game: Console) -> tuple[Course, bytes]:
    r = game.ram
    if not ready(r):
        raise RuntimeError("Expected map control")
    bank = game.cartridge()
    goal, path = route(bank, location(r))
    course = Course(game.world, goal, panel(bank, goal))
    inputs = bytearray()
    for direction in path:
        before = location(r)
        for _ in range(120):
            pad = direction if ready(r) and location(r) == before else 0
            game.step(pad)
            inputs.append(pad)
            if ready(r) and location(r) != before:
                # The last movement tick ignores new button edges, including A.
                game.step(0)
                inputs.append(0)
                break
        else:
            raise RuntimeError(f"Blocked road from {before} towards {goal}, map operation {r[0x729]}")
    if location(r) != course.cell or r[0xE5] != course.tile:
        raise RuntimeError(f"Expected {course}, found {location(r)} on {r[0xE5]:#x}")
    for i in range(2400):
        pad = A if not i or (r[0x5FD] and i % 30 == 0) else 0
        game.step(pad)
        inputs.append(pad)
        if in_control(r):
            return course, bytes(inputs)
    raise RuntimeError(f"Did not enter {course.name}")


def finish(game: Console, course: Course) -> tuple[bool, bytes]:
    if game.signal() != Signal.EXIT:
        return False, b""
    inputs = bytearray()
    r = game.ram
    exited = rescued = False
    for i in range(3600):
        if game.signal() == Signal.DEATH:
            return False, bytes(inputs)
        if r[0x14]:
            exited = True
            rescued |= bool(r[0x73C])
        if ready(r):
            if course.tile == CASTLE:
                won = rescued and game.world == course.world + 1
            else:
                won = game.world == course.world and panel(game.cartridge(), course.cell) != course.tile
            return exited and won, bytes(inputs)
        pad = A if rescued and i % 30 == 0 else 0
        game.step(pad)
        inputs.append(pad)
    return False, bytes(inputs)
