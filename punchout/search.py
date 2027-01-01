"""Store the full search tree and one leaf per simulation, including losing continuations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mario_single_env.punchout import features
from mario_single_env.punchout import plan

from .game import Match


@dataclass(frozen=True, slots=True)
class Settings:
    simulations: int
    depth: int
    commit: int


@dataclass(frozen=True, slots=True)
class Tree:
    states: np.ndarray
    links: np.ndarray
    gains: np.ndarray
    leaves: np.ndarray
    path: np.ndarray

    @property
    def best(self) -> np.ndarray:
        return self.links[self.path - 1, 1]


def play(match: Match, settings: Settings, seed: int) -> list[Tree]:
    rng = random.Random(seed)
    trees = []
    while not match.finished:
        match.advance()
        if match.finished:
            break
        tree = Tree(*plan(match.env, rng.getrandbits(31), settings.simulations, settings.depth))
        trees.append(tree)
        for move in tree.best[: settings.commit]:
            if not match.fight.ready or match.finished:
                break
            match.act(int(move))
    return trees


def archive(out: Path, match: Match, trees: list[Tree]) -> None:
    times, states, actions = zip(*match.rows, strict=True)
    np.savez_compressed(
        out,
        frames=np.asarray(times, np.int32),
        observations=np.frombuffer(b"".join(states), np.uint8).reshape(-1, features),
        actions=np.asarray(actions, np.uint8),
        controls=np.frombuffer(match.inputs, np.uint8),
        offsets=np.cumsum([0, *(len(t.links) for t in trees)], dtype=np.int32),
        states=np.concatenate([t.states for t in trees]),
        links=np.concatenate([t.links for t in trees]),
        gains=np.concatenate([t.gains for t in trees]),
        leaves=np.stack([t.leaves for t in trees]),
    )
