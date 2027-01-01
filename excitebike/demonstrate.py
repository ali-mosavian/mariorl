"""Play complete races with MCTS, then reproduce both ranks and every training observation from power-on."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .branches import replay as label_branches
from .game import LIMIT
from .game import PERIOD
from .game import Action
from .game import Game
from .game import Race
from .game import Result
from .game import buttons
from .game import next_race
from .game import rom_path
from .game import start
from .search import HORIZON
from .search import SIMULATIONS
from .search import search

TRACE = np.dtype([("inputs", "u1", (HORIZON, 2)), ("end", "u1"), ("depth", "u1"), ("score", "<f4")])


def plan(simulation: Game, snapshot: np.ndarray, rng: random.Random, records: np.ndarray) -> Action:
    simulation.load_state(snapshot)
    move, branches = search(simulation, rng, len(records))
    for record, branch in zip(records, branches, strict=True):
        record["inputs"][: len(branch.path)] = branch.path
        record["end"], record["depth"], record["score"] = branch.end, branch.depth, branch.score
    return move


def demonstrate(env: Game, rng: random.Random, out: Path, simulations: int, perturb: bool = False) -> Result:
    race = Race(env)
    simulation = Game(rom_path())
    steps = LIMIT // PERIOD
    observations = np.empty((steps, 2048), np.uint8)
    actions = np.empty((steps, 2), np.uint8)
    trace = np.zeros((steps, simulations), TRACE)
    forced = np.zeros(steps, bool)
    if perturb:
        for i in (18, 80, 140):
            forced[rng.randrange(i, i + 42)] = True
    n = 0
    while not race.done:
        observations[n] = race.ram
        move = plan(simulation, env.save_state(), rng, trace[n])
        actions[n] = move
        race.play(buttons(move, forced[n]))
        n += 1
    result = race.result()
    np.savez_compressed(
        out, ram=observations[:n], actions=actions[:n], trace=trace[:n], forced=forced[:n], rank=result.rank or 0
    )
    return result


def verify(env: Game, path: Path, expected: Result | None = None, render: bool = True) -> Result:
    with np.load(path) as demo:
        ram, actions = demo["ram"], demo["actions"]
        rank = int(demo["rank"])
        forced = demo.get("forced", np.zeros(len(actions), bool))
    race = Race(env, render=render)
    for observation, action, error in zip(ram, actions.tolist(), forced, strict=True):
        if race.done or not np.array_equal(observation, race.ram):
            raise RuntimeError(f"Replay diverged in {path} at {race.frames}")
        race.play(buttons(tuple(action), error))
    result = race.result()
    if (result.rank or 0) != rank or (expected is not None and result != expected):
        raise RuntimeError(f"Result diverged in {path}")
    return result


def collect(
    folder: Path, mode: str, track: int, delay: int, simulations: int = SIMULATIONS, perturb: bool = False
) -> list[dict]:
    rng = random.Random((delay * 10 + track) * 2 + int(mode == "B"))
    folder.mkdir(parents=True, exist_ok=True)
    env = start(mode, track, delay)
    replay = start(mode, track, delay, True)
    results = []
    for name in ("challenge", "final"):
        if name == "final":
            next_race(env, track)
            next_race(replay, track, True)
        path = folder / f"{mode}{track}-{delay}-{name}.npz"
        result = demonstrate(env, rng, path, simulations, perturb)
        verify(replay, path, result)
        results.append(dict(mode=mode, track=track, delay=delay, **asdict(result)))
        if not result.advances:
            break
    return results


def resume(mode: str, prefix: list[Path], render: bool) -> Game:
    env = start(mode, 1, 0, render)
    for i, path in enumerate(prefix):
        if i:
            next_race(env, i, render)
        if not verify(env, path, render=render).won:
            raise RuntimeError(f"Unsuccessful campaign prefix {path}")
    next_race(env, len(prefix), render)
    return env


def extend(folder: Path, mode: str) -> list[dict]:
    demos = folder / "demos"
    dest = folder / "branches"
    dest.mkdir(exist_ok=True)
    prefix = [demos / f"{mode}1-0-{leg}.npz" for leg in ("challenge", "final")]
    rng = random.Random(0)
    rows = []
    for track in range(2, 6):
        for trial, tag in enumerate(("chain", "retry", "retry2")):
            path = demos / f"{mode}{track}-0-{tag}.npz"
            engine = resume(mode, prefix, False)
            budget = SIMULATIONS if trial < 2 else SIMULATIONS + 8
            result = demonstrate(engine, random.Random(trial) if trial else rng, path, budget)
            verify(resume(mode, prefix, True), path, result)
            counts = label_branches(resume(mode, prefix, False), path, dest / path.name)
            rows.append(dict(mode=mode, track=track, trial=trial, **asdict(result), **counts))
            if result.won:
                prefix.append(path)
                break
        else:
            break
    return rows
