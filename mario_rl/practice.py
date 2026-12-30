"""Teach the four phases of a four-frame decision, then verify additional starts by playing them."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from .demos import compatible
from .demos import inputs
from .demos import name
from .demos import read
from .demos import record
from .demos import replay
from .game import LEVELS
from .game import Game
from .game import Level
from .game import advance
from .game import idle
from .game import start
from .routes import Route
from .routes import repair
from .trajectories import Snapshot
from .trajectories import Trace

SMALL = (0, 1, 2, 3, 12, 13, 14, 15, 128, 146, 155, 201, 308)
PRACTICE = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    18,
    19,
    21,
    22,
    24,
    25,
    27,
    28,
    30,
    31,
    32,
    128,
    132,
    136,
    137,
    140,
    144,
    146,
    148,
    152,
    155,
    156,
    160,
    164,
    168,
    169,
    172,
    176,
    178,
    180,
    184,
    187,
    188,
    192,
    196,
    200,
    201,
    204,
    208,
    210,
    212,
    216,
    219,
    220,
    224,
    228,
    232,
    233,
    236,
    240,
    242,
    244,
    248,
    251,
    252,
    260,
    264,
    272,
    276,
    284,
    288,
    296,
    300,
    308,
)
MOVING = {(1, 2), (3, 2), (5, 1), (8, 1), (8, 2)}


class Opening(StrEnum):
    WAIT = "wait"
    APPROACH = "approach"
    STILL = "still"


def opening(level: Level, delay: int, style: Opening) -> tuple[Game, bytes]:
    env = start(level)
    if not idle(env, delay):
        raise ValueError((level, delay))
    actions = bytearray()
    if style == Opening.WAIT:
        while delay + 4 * len(actions) < 599:
            if advance(env, 0):
                raise RuntimeError("Unsafe wait")
            actions.append(0)
    else:
        threshold = 56 if style == Opening.STILL else 48 if level in ((8, 2), (1, 2)) else 32
        ram = env.ram_buffer()
        while int(ram[0x6E]) * 256 + int(ram[0x87]) >= threshold:
            action = 6 if style == Opening.APPROACH and len(actions) < 10 else 0
            if len(actions) >= 120 or advance(env, action):
                raise RuntimeError("Unsafe approach")
            actions.append(action)
        for _ in range(10):
            if advance(env, 4):
                raise RuntimeError("Unsafe jump")
            actions.append(4)
    if env.player_state != 8:
        raise RuntimeError("Lost control during opening")
    return env, bytes(actions)


def phased(out: Path, level: Level, style: Opening) -> dict[int, bytes]:
    tag = name(level)
    hint = read(out / "teacher" / f"{tag}.npz")
    hints = [hint]
    known: dict[bytes, int] = {}
    order = (1, 3, 2, 0) if level == (7, 1) else (0, 1, 2, 3)
    direct = level in ((3, 1), (4, 1))
    route = Route.LEGACY_CLOCK
    base = 8102
    if style != Opening.WAIT or level == (7, 1):
        base = 512 if level == (7, 1) else 402 if style == Opening.STILL else 902
        route = Route.CLOCK
    if direct:
        hints = []
        route = Route.CLOCK
    suffixes = {}
    for delay in order:
        env, prefix = opening(level, delay, style)
        initial = Snapshot.take(env, b"", level)
        trace = Trace(out / "trees" / style / f"{tag}-{delay:03d}.npz", level, delay)
        trace.opening = prefix

        def valid(tail: bytes, prefix: bytes = prefix, delay: int = delay) -> bool:
            if not tail or tail[0] == 0:
                return False
            check = start(level)
            if not idle(check, delay):
                return False
            actions = prefix + tail
            row = replay(check, level, actions, False)
            if row is None:
                return False
            _, _, keys = inputs(row[0], actions)
            return compatible(keys, actions, known)

        winner = next((suffix for suffix in dict.fromkeys(hints) if valid(suffix)), None)
        if winner is None:
            for j in range(7):
                seed = base + 31 * LEVELS.index(level) + 199 * delay + 5147 * j
                prior = hints[j % len(hints)] if hints else b""
                if j >= 2 and len(hints) > 1:
                    prior = hints[0][: max(50, len(hints[0]) - 37 * (j - 1))]
                result = repair(trace, initial, prior, 195 if direct else seed, 1100 if direct else 4000, route)
                if valid(result):
                    winner = result
                    break
                if direct:
                    break
        trace.save()
        if winner is None:
            raise RuntimeError(f"No compatible route at {level} delay {delay}")
        suffixes[delay] = winner
        hints.insert(0, winner)
    return suffixes


def aligned(out: Path) -> bytes:
    level = (1, 2)
    hint = read(out / "base" / "1-2.npz")
    trace = Trace(out / "trees" / "aligned" / "1-2.npz", level, 0)
    result = repair(trace, Snapshot.take(start(level), b"", level), hint, 61, 16000, Route.LEGACY_CLOCK)
    trace.save()
    return result


def practice(out: Path, level: Level) -> int:
    style = Opening.WAIT if level not in MOVING else Opening.STILL if level == (1, 2) else Opening.APPROACH
    suffixes = phased(out, level, style)
    delays = PRACTICE if level in MOVING else SMALL
    for delay in delays:
        if level == (1, 2) and delay == 0:
            actions = aligned(out)
        else:
            prefix = opening(level, delay, style)[1] if style != Opening.WAIT else bytes((602 - delay) // 4)
            actions = prefix + suffixes[delay % 4]
        env = start(level)
        if not idle(env, delay, True):
            raise RuntimeError("Unsafe start")
        record(out / "practice" / f"{name(level)}-{delay:03d}.npz", env, level, delay, actions)
    return len(delays)
