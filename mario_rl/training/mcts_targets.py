"""Policy improvement targets from completed MCTS games, including unsuccessful attempts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import confirm_finish
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.models.level_policy import COUNTDOWN_SIZE
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.level_policy import histories
from mario_rl.models.level_policy import observe


type Episode = tuple[np.ndarray, ...]
type Labels = dict[bytes, int]


def labels(episode: Episode, size: int) -> Labels | None:
    # Each feature column has a constant on-value. Preserve padding separately from NOOP.
    inputs = np.packbits(episode[0][:, :size] != 0, axis=1)
    history = bytes([255]) * HISTORY + episode[2].astype("u1").tobytes()
    proposed = {}
    for i, row in enumerate(inputs):
        observation = row.tobytes() + history[i : i + HISTORY]
        action = history[i + HISTORY]
        if proposed.setdefault(observation, action) != action:
            return None
    return proposed


def agree(a: Labels, b: Labels) -> bool:
    return all(b.get(k, v) == v for k, v in a.items())


def compatible_episodes(
    records: list[dict],
    episodes: list[Episode],
    size: int,
    replay: Callable[[dict], Episode],
    campaigns: dict[tuple[int, int], list[Episode]],
) -> list[Episode]:
    # Only a common winning route can resolve a timing difference invisible until death.
    accepted = []
    skipped = shared = 0
    by_level = groupby(zip(records, episodes, strict=True), key=lambda pair: tuple(pair[0]["level"]))
    for level, group in by_level:
        # Replacing a campaign segment would change every stage that follows it.
        required = {}
        for segment in campaigns.get(level, []):
            fixed = labels(segment, size)
            if fixed is None or not agree(fixed, required):
                raise ValueError(f"Conflicting campaign controls on {level}")
            required.update(fixed)
        chosen: dict[int, tuple[Episode, Labels]] = {}
        for delay, options in groupby(group, key=lambda pair: pair[0]["delay"]):
            pending = []
            for source, episode in options:
                mapping = labels(episode, size)
                if mapping is None or not agree(mapping, required):
                    continue
                conflicts = [d for d, (_, known) in chosen.items() if not agree(mapping, known)]
                if not conflicts:
                    chosen[delay] = episode, mapping
                    break
                pending.append((source, episode, mapping, conflicts))
            else:
                for source, episode, mapping, conflicts in pending:
                    replacements = {delay: (episode, mapping)}
                    for other in conflicts:
                        try:
                            alternate = replay(source | {"delay": other})
                        except ValueError:
                            break
                        updated = labels(alternate, size)
                        if (
                            updated is None
                            or not agree(updated, required)
                            or any(not agree(updated, known) for d, (_, known) in chosen.items() if d not in conflicts)
                            or any(not agree(updated, known) for _, known in replacements.values())
                        ):
                            break
                        replacements[other] = alternate, updated
                    else:
                        chosen.update(replacements)
                        shared += len(conflicts)
                        break
                else:
                    skipped += 1
        accepted.extend(e for e, _ in chosen.values())
    if skipped or shared:
        print(f"Reverified {shared} replacements, skipped {skipped} incompatible starts", flush=True)
    if not accepted:
        raise ValueError("No compatible demonstrations")
    return accepted


def replay_roots(path: Path) -> tuple[np.ndarray, ...] | None:
    row = json.loads(path.read_text())
    actions = np.asarray(row["actions"], dtype=np.int64)
    plans = row["plans"]
    offset = total = 0
    votes = {}
    for plan in plans:
        if plan["at"] != offset or plan["n"] < 1:
            raise ValueError(f"Noncontiguous plans in {path}")
        if counts := plan["visits"]:
            if len(counts) != len(BUTTONS) or min(counts) < 0 or counts[actions[offset]] < 1:
                raise ValueError(f"Invalid visit counts in {path} at {offset}")
            total += sum(counts)
            votes[offset] = np.asarray(counts, dtype=np.float32) / sum(counts)
        offset += plan["n"]
    controls = bytes(BUTTONS[a] for a in actions)
    if (
        offset != len(actions)
        or total != row["simulations"]
        or hashlib.sha256(controls).hexdigest() != row["controls_sha256"]
    ):
        raise ValueError(f"Search record and controls disagree in {path}")
    if not votes:
        return None
    level = tuple(row["level"])
    env = start(level)
    if not idle(env, row["delay"]):
        raise ValueError(f"Could not reach the first decision of {path}")
    states = []
    for i, action in enumerate(actions):
        if i in votes:
            states.append(env.ram_buffer().copy())
        if advance(env, int(action)) and i + 1 != len(actions):
            raise ValueError(f"Unexpected terminal state in {path} at {i}")
    clear, _, _ = confirm_finish(env, level, False)
    if clear != row["clear"]:
        raise ValueError(f"Replay does not match the recorded outcome of {path}")
    past = histories(actions)[list(votes)]
    return observe(np.stack(states), COUNTDOWN_SIZE, history=past), past, np.stack(list(votes.values()))


def search_targets(
    folders: list[Path], parent: str, workers: int, device: str, size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    files = []
    for folder in folders:
        run = json.loads((folder / "run.json").read_text())
        attempts = json.loads((folder / "attempts.json").read_text())
        expected = len(run["levels"]) * len(run["delays"]) * run["trials"]
        if len({r["path"] for r in attempts}) != expected or len(attempts) != expected:
            raise ValueError(f"Missing or duplicate self-play attempts in {folder}")
        if run["policy_sha256"] != parent or any(r["policy_sha256"] != parent for r in attempts):
            raise ValueError(f"Self-play did not use the starting checkpoint in {folder}")
        files.extend(folder / r["path"] for r in attempts)
    with ProcessPoolExecutor(workers) as pool:
        results = [r for r in pool.map(replay_roots, files) if r is not None]
    if not results:
        raise ValueError("No MCTS visits were recorded")
    states, past, policies = (torch.as_tensor(np.concatenate(a), device=device) for a in zip(*results, strict=True))
    print(f"Verified {len(policies)} search roots in {len(results)} of {len(files)} games", flush=True)
    return states[:, :size], past, policies
