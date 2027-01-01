"""Weight every sampled continuation, including revisits and unsuccessful branches."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from mario_single_env.punchout import features

from .series import Episode


def continuations(links: np.ndarray, offsets: np.ndarray, leaves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Parents and leaves use local, one-based node IDs. Zero denotes the unplayed root.
    sizes = np.diff(offsets)
    if offsets[0] or offsets[-1] != len(links) or np.any(sizes < 1) or len(sizes) != len(leaves):
        raise ValueError("Invalid tree boundaries")
    base = np.repeat(offsets[:-1], sizes)
    parents = links[:, 0]
    if (
        np.any(parents < 0)
        or np.any(base + parents > np.arange(len(links)))
        or np.any(leaves < 1)
        or np.any(leaves > sizes[:, None])
    ):
        raise ValueError("Invalid tree edges")
    parent = np.where(parents, base + parents - 1, -1)
    cursor = (offsets[:-1, None] + leaves - 1).ravel()
    hits = np.zeros(len(cursor), bool)
    visits = np.zeros(len(links), np.int32)
    risk = np.zeros(len(links), np.float32)
    while len(cursor):
        hits |= links[cursor, 4] > 0
        np.add.at(visits, cursor, 1)
        np.add.at(risk, cursor, hits)
        previous = parent[cursor]
        active = previous >= 0
        cursor, hits = previous[active], hits[active]
    if np.any(visits == 0) or not np.array_equal(visits, links[:, 2]):
        raise ValueError("Visit counts do not account for all branches")
    return visits, risk / visits.astype(np.float32)


@dataclass(frozen=True, slots=True)
class Examples:
    states: np.ndarray
    actions: np.ndarray

    @classmethod
    def from_wins(cls, episodes: list[Episode]) -> Examples:
        states = []
        actions = []
        for episode in episodes:
            if episode.won:
                with np.load(episode.path) as data:
                    states.append(data["observations"])
                    actions.append(data["actions"])
        return cls(np.concatenate(states), np.concatenate(actions))


@dataclass(frozen=True, slots=True)
class Feedback(Examples):
    gain: np.ndarray
    risk: np.ndarray
    weights: np.ndarray
    visits: int


def feedback(episodes: list[Episode], workers: int) -> Feedback:
    sizes = [e.row["branches"] for e in episodes]
    n = sum(sizes)
    states = np.empty((n, features), np.uint8)
    actions = np.empty(n, np.uint8)
    gains = np.empty(n, np.float32)
    risk = np.empty(n, np.float32)
    visits = np.empty(n, np.int32)
    group = np.empty(n, np.int32)
    slices = [slice(end - size, end) for end, size in zip(np.cumsum(sizes), sizes, strict=True)]
    outcomes = {"WON": 0, "LOST": 1, "CUTOFF": 2}

    def load(episode: Episode, span: slice) -> None:
        with np.load(episode.path) as data:
            links = data["links"]
            leaves = data["leaves"]
            if leaves.size != episode.row["simulations"]:
                raise ValueError("Missing simulations")
            visits[span], risk[span] = continuations(links, data["offsets"], leaves)
            states[span] = data["states"]
            actions[span] = links[:, 1]
            gains[span] = data["gains"][:, 1]
            group[span] = len(outcomes) * episode.row["opponent"] + outcomes[episode.row["result"]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(load, episodes, slices))
    # Equal weight per represented opponent, result and gain sign. Within a group every visit counts.
    group = 3 * group + 1 + np.sign(gains).astype(np.int32)
    mass = np.bincount(group, weights=visits)
    weights = visits.astype(np.float32)
    weights *= (n / np.count_nonzero(mass)) / mass[group]
    return Feedback(states, actions, np.tanh(gains / 24), risk, weights, int(visits.sum()))
