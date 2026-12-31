"""Player-relative terrain and moving objects, shared by search and greedy play."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .game import CHEST
from .game import DOWN
from .game import ENCOUNTER
from .game import LEFT
from .game import OBJECT_ID
from .game import OBJECT_STATE
from .game import ORB
from .game import RIGHT
from .game import UP
from .game import WAND_STATE
from .game import A
from .game import B
from .game import Console
from .game import object_position
from .game import position
from .game import signed
from .game import word

PAGE_WIDTH = 16
PAGE_HEIGHT = 27
COLUMNS = 12
ROWS = 10
OBJECTS = 5
OBJECT_FIELDS = 8
INPUTS = 40 + OBJECTS * OBJECT_FIELDS + ROWS * COLUMNS
EMPTY = bytes([128]) * OBJECT_FIELDS


def centered(value: int) -> int:
    return min(255, max(0, 128 + value))


@lru_cache(maxsize=64)
def solidity(thresholds: bytes) -> bytes:
    # Each tile quadrant has separate floor and wall thresholds.
    return bytes(
        85 * (tile >= thresholds[tile >> 6]) + 170 * (tile >= thresholds[4 + (tile >> 6)]) for tile in range(256)
    )


@lru_cache(maxsize=4096)
def strips(x: int, y: int) -> tuple[tuple[int, int, int], ...]:
    spans = []
    for row in range(y - 6, y - 6 + ROWS):
        column = x - 2
        left = COLUMNS
        while left:
            page, start = divmod(column, PAGE_WIDTH)
            length = min(left, PAGE_WIDTH - start)
            offset = (page * PAGE_HEIGHT + row) * PAGE_WIDTH + start
            if page < 0 or page >= 15 or not 0 <= row < PAGE_HEIGHT:
                offset = -1
            spans.append((page, offset, length))
            column += length
            left -= length
    return tuple(spans)


def terrain(bank: bytes, x: int, y: int, last_page: int) -> bytes:
    cells = bytearray()
    for page, offset, length in strips(x // 16, y // 16):
        if offset < 0 or page > last_page:
            cells.extend(bytes(length))
        else:
            cells.extend(bank[offset : offset + length])
    return cells.translate(solidity(bank[0x1E94:0x1E9C]))


def objects(r: memoryview, x: int, y: int) -> bytes:
    nearby = []
    for i in range(8):
        if not (state := r[OBJECT_STATE + i]):
            continue
        ox, oy = object_position(r, i)
        dx, dy = ox - x, oy - y
        if abs(dx) > 224 or abs(dy) > 200:
            continue
        vx, vy = signed(r[0xBE + i]), signed(r[0xD0 + i])
        item = bytes(
            (
                centered(dx),
                centered(dy),
                centered(vx * 2),
                centered(vy * 2),
                r[OBJECT_ID + i],
                min(255, state * 32),
                r[0x518 + i],
                r[0x520 + i],
            )
        )
        nearby.append((dx * dx + dy * dy, item))
    nearby.sort()
    return b"".join(item for _, item in nearby[:OBJECTS]) + EMPTY * max(0, OBJECTS - len(nearby))


def observe(game: Console, previous: int) -> bytes:
    r = game.ram
    x, y = position(r)
    player = bytes(
        (
            min(255, x >> 4),
            x & 255,
            (x & 15) * 16,
            min(255, y >> 1),
            (y & 15) * 16,
            centered(2 * signed(r[0xBD])),
            centered(signed(r[0xCF])),
            255 * bool(r[0xD8]),
            r[0xAB],
            r[0xB4],
            r[0x3DD],
            r[0xED] * 32,
            255 * bool(r[0x580]),
            255 * bool(r[0x58C]),
            255 * bool(r[0x3DE]),
            r[0x70A] * 8,
            min(255, r[0x22] * 16),
            255 * bool(r[0x552]),
            r[0x74D],
            r[0x75F],
            r[0x5F1] * 4,
            r[0x5F0] * 16,
            255 * bool(r[0x41F]),
            255 * bool(r[0x56D]),
            255 * bool(r[0x6A4]),
            255 * bool(r[0x729] == ENCOUNTER),
            min(255, r[WAND_STATE] * 32),
            *r[0x602:0x607],
            r[0x15],
            r[0xFC],
            *(255 * bool(previous & pad) for pad in (A, B, UP, DOWN, LEFT, RIGHT)),
        )
    )
    return player + objects(r, x, y) + terrain(game.cartridge(), x, y, r[0x22])


@dataclass(slots=True, frozen=True)
class Scene:
    x: int
    y: int
    scroll: int
    room: bytes
    automatic: bool
    transit: bool
    grounded: bool
    width: int
    target: tuple[int, int] | None = None
    pickup: bool = False

    @classmethod
    def read(cls, game: Console) -> Scene:
        r = game.ram
        bank = game.cartridge()
        # Multi-hit actors own the hit counters in cartridge RAM. Their slot can turn into a pickup.
        slot = next(
            (i for i in range(5) if r[OBJECT_STATE + i] == 2 and (bank[0x1CF6 + i] or r[0x729] == ENCOUNTER)), None
        )
        return cls(
            *position(r),
            word(r, 0xFD, 0x12),
            bank[0x1EB9:0x1EBB],
            bool(r[0x580]),
            bool(r[0x58C] or r[0x3DE]),
            not r[0xD8],
            (r[0x22] + 1) * 256,
            object_position(r, slot) if slot is not None else None,
            slot is not None and (r[OBJECT_ID + slot] in (CHEST, ORB) or r[WAND_STATE] > 0),
        )
