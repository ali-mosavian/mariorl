"""Ask MCTS about positions encountered by a frozen student. The student's inputs never become imitation labels."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .branches import replay
from .demonstrate import TRACE
from .demonstrate import plan
from .demonstrate import verify
from .evaluate import player
from .game import LIMIT
from .game import PERIOD
from .game import Game
from .game import Race
from .game import buttons
from .game import next_race
from .game import rom_path
from .game import start
from .search import SIMULATIONS


def investigate(policy: Path, folder: Path, prefix: Path, mode: str, track: int, delay: int, final: bool) -> dict:
    def begin(render: bool = False) -> Game:
        game = start(mode, track, delay, render)
        # Isolate final recovery even if the student fails to qualify after a mistake in the Challenge.
        if final:
            if not verify(game, prefix, render=render).advances:
                raise RuntimeError(f"Unqualified prefix {prefix}")
            next_race(game, track, render)
        return game

    rng = random.Random(4242 + ((delay * 10 + track) * 2 + int(mode == "B")) * 2 + int(final))
    model = player(policy)
    game = begin()
    race = Race(game)
    limit = LIMIT // PERIOD
    observations = np.empty((limit, 2048), np.uint8)
    actions = np.empty((limit, 2), np.uint8)
    forced = np.zeros(limit, bool)
    selected = np.zeros(limit, bool)
    for lower in (11, 54, 112):
        forced[rng.randrange(lower, lower + 40)] = True
    # Keep background positions as well as up to four decisions preceding each crash.
    selected[rng.randrange(20) :: 20] = True
    recent = []
    snapshots = {}
    crisis = set()
    n = 0
    while not race.done:
        r = race.ram
        observations[n] = r
        if r[0x98] or r[0x9C]:
            recent = []
            selected[n] = False
        else:
            recent = (recent + [(n, game.save_state())])[-4:]
            if selected[n]:
                snapshots[n] = recent[-1][1]
        action = model.act(r)
        actions[n] = action
        before = race.crashes
        race.play(buttons(action, forced[n]))
        if race.crashes > before:
            for i, snapshot in recent:
                selected[i] = True
                snapshots[i] = snapshot
                crisis.add(i)
            recent = []
        n += 1
    result = race.result()
    simulation = Game(rom_path())
    trace = np.zeros((len(snapshots), SIMULATIONS), TRACE)
    for roots, records in zip(np.flatnonzero(selected[:n]), trace, strict=True):
        plan(simulation, snapshots[roots], rng, records)
    file = f"{mode}{track}-{delay}-learner{int(final)}.npz"
    path = folder / "demos" / file
    np.savez_compressed(
        path,
        ram=observations[:n],
        actions=actions[:n],
        rank=result.rank or 0,
        forced=forced[:n],
        selected=selected[:n],
        trace=trace,
    )
    verify(begin(True), path, result)
    data = replay(begin(), path, folder / "branches" / file)
    return dict(**asdict(result), **data, selected=len(snapshots), crisis=len(crisis))
