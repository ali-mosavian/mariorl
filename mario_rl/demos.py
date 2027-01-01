"""Generate and replay training demonstrations. Only verified finishes provide button labels."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .game import BUTTONS
from .game import FRAME_SKIP
from .game import LEVELS
from .game import Game
from .game import Level
from .game import confirm_finish
from .game import enter_level
from .game import idle
from .game import power_on
from .game import start
from .game import terminal
from .policy import histories
from .policy import observe
from .routes import Route
from .routes import repair
from .routes import rescue
from .search import explore
from .trajectories import Snapshot
from .trajectories import Trace


def name(level: Level) -> str:
    return f"{level[0]}-{level[1]}"


def replay(env: Game, level: Level, actions: bytes, render: bool = True) -> tuple[np.ndarray, str] | None:
    ram = env.ram_buffer()
    states = np.empty((len(actions), len(ram)), dtype=np.uint8)
    step = env.step_raw_render if render else env.step_raw
    digest = hashlib.blake2b(digest_size=16)
    for i, action in enumerate(actions):
        states[i] = ram
        for _ in range(FRAME_SKIP):
            step(BUTTONS[action])
            digest.update(ram)
            if terminal(env):
                break
        if terminal(env):
            if i + 1 != len(actions) or not confirm_finish(env, level, render)[0]:
                return None
            return states, digest.hexdigest()
    return None


def record(path: Path, env: Game, level: Level, delay: int, actions: bytes) -> str:
    result = replay(env, level, actions)
    if result is None:
        raise ValueError(f"{level} failed replay at delay {delay}")
    states, digest = result
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, level=level, delay=delay, actions=np.frombuffer(actions, np.uint8), ram=states, digest=digest
    )
    return digest


def read(path: Path) -> bytes:
    with np.load(path) as data:
        return data["actions"].tobytes()


def inputs(ram: np.ndarray, actions: bytes) -> tuple[np.ndarray, np.ndarray, list[bytes]]:
    past = histories(actions)
    state = observe(ram, past)
    # Each feature is either zero or its fixed scale. A bit per feature preserves equality.
    packed = np.column_stack((np.packbits(state != 0, axis=1), past))
    return state, past, [row.tobytes() for row in packed]


def compatible(keys: list[bytes], actions: bytes, known: dict[bytes, int]) -> bool:
    proposed = {}
    for key, action in zip(keys, actions, strict=True):
        if known.get(key, action) != action or proposed.setdefault(key, action) != action:
            return False
    known.update(proposed)
    return True


def teacher(out: Path, level: Level) -> dict:
    tag = name(level)
    trace = Trace(out / "trees" / "teacher" / f"{tag}.npz", level, 0)
    actions = explore(level, trace)
    attempts = len(trace.leaves)
    if not actions:
        actions = rescue(level, trace)
    trace.save()
    digest = record(out / "teacher" / f"{tag}.npz", start(level), level, 0, actions)
    return dict(
        level=tag,
        puct=attempts,
        uct=len(trace.leaves) - attempts,
        decisions=len(actions),
        buttons=hashlib.sha256(bytes(BUTTONS[a] for a in actions)).hexdigest(),
        ram=digest,
    )


def campaign(out: Path, delay: int | None) -> int:
    # Each course starts from the actual previous exit, including its score, time and enemy state.
    env = power_on()
    group = "base" if delay is None else f"game-{delay}"
    count = 0
    for i, level in enumerate(LEVELS):
        tag = name(level)
        enter_level(env, level, True)
        wait = (delay or 0) if not i else 0
        if not idle(env, wait, True):
            raise RuntimeError(f"Bad campaign delay in {level}")
        trace = Trace(out / "trees" / group / f"{tag}.npz", level, wait)
        if delay is None:
            hint = read(out / "teacher" / f"{tag}.npz")
            seed = 35 + i
            route = Route.LEGACY_CLOCK
        else:
            hint = read(out / "base" / f"{tag}.npz" if i else out / "practice" / f"{tag}-{delay:03d}.npz")
            seed = 1450 + delay + i
            water_exit = (2, 2) if delay == 0 else (7, 2)
            route = Route.CLOCK if level >= water_exit else Route.LEGACY_CLOCK
        actions = repair(trace, Snapshot.take(env, b"", level), hint, seed, 16000, route)
        trace.save()
        record(out / group / f"{tag}.npz", env, level, wait, actions)
        count += len(actions)
        print(f"{group} {tag} {len(actions)} decisions, {len(trace.leaves)} simulations", flush=True)
    return count
