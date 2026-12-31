"""Replay every tree simulation from its own root and attach a target to each input."""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path

import numpy as np

from .game import Game
from .game import Race
from .game import buttons
from .game import next_race
from .game import rom_path
from .game import start
from .search import HORIZON
from .search import End
from .search import advance
from .search import speed


class Outcome(IntEnum):
    CUTOFF = 0
    CRASH = 1
    OVERHEAT = 2
    FIRST = 3
    LOWER = 4


def resolve(env: Game, end: End) -> tuple[Outcome, int]:
    if end == End.FINISH:
        result = Race(env).result()
        if result.rank is None:
            raise RuntimeError("Missing finish rank")
        return (Outcome.FIRST if result.won else Outcome.LOWER), result.rank
    return Outcome(end.value), 0


def replay(env: Game, demo: Path, dest: Path) -> dict:
    with np.load(demo) as file:
        recorded, actions, trace, rank = file["ram"], file["actions"], file["trace"], int(file["rank"])
        selected = file.get("selected", np.ones(len(actions), bool))
        forced = file.get("forced", np.zeros(len(actions), bool))
    if len(selected) != len(actions) or int(selected.sum()) != len(trace):
        raise ValueError(f"Missing search roots in {demo}")
    race = Race(env)
    # Reading an alternate results screen can change the next race's RNG after a rewind.
    # Only the disposable instance ever runs the counterfactual inputs.
    simulation = Game(rom_path())
    ram = simulation.ram_buffer()
    states = np.empty((trace.size * HORIZON, 2048), np.uint8)
    indices = np.full((*trace.shape, HORIZON), -1, np.int32)
    values = np.zeros(indices.shape, np.float32)
    outcomes = np.empty(trace.shape, np.uint8)
    ranks = np.zeros(trace.shape, np.uint8)
    count = 0
    i = -1
    for step, move in enumerate(actions.tolist()):
        if not np.array_equal(recorded[step], race.ram):
            raise RuntimeError(f"Different root {demo} / {step}")
        if not selected[step]:
            race.play(buttons(tuple(move), forced[step]))
            continue
        i += 1
        root = env.save_state()
        paths = {}
        ids = {}
        for j, record in enumerate(trace[i]):
            key = record["inputs"].tobytes()
            if key in paths:
                k = paths[key]
                first = trace[i, k]
                if first["end"] != record["end"] or first["score"] != record["score"]:
                    raise RuntimeError(f"Different rollout {demo} / {i} / {j}")
                indices[i, j], values[i, j] = indices[i, k], values[i, k]
                outcomes[i, j], ranks[i, j] = outcomes[i, k], ranks[i, k]
                continue
            paths[key] = j
            simulation.load_state(root)
            reward = 0.0
            end = End.LIVE
            for n, (throttle, steer) in enumerate(record["inputs"].tolist()):
                if not throttle:
                    break
                prefix = key[: 2 * n]
                if prefix not in ids:
                    ids[prefix] = count
                    states[count] = ram
                    count += 1
                indices[i, j, n] = ids[prefix]
                values[i, j, n] = reward
                gain, end = advance(simulation, ram, (throttle, steer), HORIZON - n)
                reward += gain
                if end:
                    break
            score = reward + 23 * (3.25 if end == End.FINISH else speed(ram))
            if end != record["end"] or abs(score - record["score"]) > 0.0001:
                raise RuntimeError(f"Different rollout {demo} / {i} / {j}")
            outcomes[i, j], ranks[i, j] = resolve(simulation, end)
            values[i, j] = score - values[i, j]
        race.play(buttons(tuple(move), forced[step]))
    if (race.result().rank or 0) != rank:
        raise RuntimeError("Different replay rank")
    if not np.array_equal(indices >= 0, trace["inputs"][:, :, :, 0] != 0):
        raise RuntimeError("Missing decisions in replay")
    # Identical prefixes share RAM. Every simulation still has its own full row of targets.
    np.savez_compressed(dest, states=states[:count], indices=indices, values=values, outcomes=outcomes, ranks=ranks)
    return dict(
        file=demo.name,
        states=count,
        decisions=int((indices >= 0).sum()),
        rollouts=int(trace.size),
        outcomes={o.name: int((outcomes == o).sum()) for o in Outcome},
    )


def build(folder: Path, mode: str, track: int, delay: int) -> list[dict]:
    dest = folder / "branches"
    dest.mkdir(exist_ok=True, parents=True)
    env = start(mode, track, delay)
    rows = []
    for name in ("challenge", "final"):
        file = f"{mode}{track}-{delay}-{name}.npz"
        demo = folder / "demos" / file
        if not demo.exists():
            if name == "challenge":
                raise FileNotFoundError(demo)
            break
        if name == "final":
            next_race(env, track)
        rows.append(replay(env, demo, dest / file))
    return rows
