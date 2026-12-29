"""Reproduce the live game and every matched first-action rollout before learning from it."""

from __future__ import annotations

import base64
import hashlib
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.mcts.recovery import snapshot
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import end_state
from mario_rl.mcts.rollout import roll
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.reaction import Responses
from mario_rl.training.interventions import Level
from mario_rl.training.recovery_eval import checkpoint
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save

RISK_STEPS = 24
N = len(BUTTONS)
type Arrays = dict[str, np.ndarray]


def targets(branch: dict, horizon: int = RISK_STEPS) -> tuple[int, int]:
    end = End(branch["outcome"])
    if end == End.INVALID:
        raise ValueError("Unconfirmed stage transition")
    value = int(end == End.WIN) if end in (End.WIN, End.DEATH, End.TIMEOUT) else -1
    # Censor short rollouts. A confirmed finish is safe even if it ended before the horizon.
    if end == End.DEATH:
        risk = int(branch["frames"] + branch["ending_frames"] <= horizon * FRAME_SKIP)
    elif end == End.WIN or branch["frames"] >= horizon * FRAME_SKIP:
        risk = 0
    else:
        risk = -1
    return value, risk


def fixed_length(controls: bytes) -> np.ndarray:
    return np.frombuffer(controls[-HISTORY:].rjust(HISTORY, bytes([N])), dtype=np.uint8)


def check_end(env: Any, level: Level, record: dict, frames: int) -> None:
    if (
        frames != record["frames"]
        or record["x"] != position(env)
        or hashlib.sha256(env.ram_buffer()).hexdigest() != record["ram"]
    ):
        raise ValueError(f"{level} branch replay diverged at {frames} frames")
    if terminal(env) or (env.world, env.stage) != level:
        end, count = end_state(env, level, False)
        if record["outcome"] != end or record["ending_frames"] != count:
            raise ValueError("Terminal outcome disagrees with replay")
    elif record["outcome"] not in (End.STALL, End.LIMIT, End.EARLY):
        raise ValueError("Nonterminal state labelled terminal")


def verify_tree(env: Any, sim: Any, level: Level, tree: dict, controls: bytes) -> tuple[np.ndarray, np.ndarray]:
    state = snapshot(env)
    if (
        hashlib.sha256(state).hexdigest() != tree["state"]
        or state.tobytes() != zlib.decompress(base64.b64decode(tree["snapshot"], validate=True))
        or hashlib.sha256(env.ram_buffer()).hexdigest() != tree["ram"]
    ):
        raise ValueError("Mismatched search root")
    records = tree["branches"]
    visits = [0] * N
    labels = []
    for i, branch in enumerate(records):
        actions = decode(branch["actions"])
        if not actions or len(actions) > tree["budget"]:
            raise ValueError("Branch outside the allowed budget")
        visits[actions[0]] += 1
        if i >= N:
            continue
        if branch["edge"] != str(i) or actions[0] != i:
            raise ValueError("Missing or repeated matched first action")
        if branch["outcome"] == End.LIMIT and len(actions) != tree["budget"]:
            raise ValueError("Mismatched rollout budget")
        sim.load_state(state)
        frames = 0
        for button in actions:
            if terminal(sim):
                raise ValueError("Branch continued after terminal state")
            for _ in range(FRAME_SKIP):
                sim.step_raw(BUTTONS[button])
                frames += 1
                if terminal(sim):
                    break
        check_end(sim, level, branch, frames)
        labels.append(targets(branch))
    # Restore the filters shared by FCEUmm instances before playing on.
    sim.load_state(state)
    if len(labels) != N or visits != tree["visits"]:
        raise ValueError("Incomplete search visits")
    applied = controls[tree["at"] :]
    choice = decode(records[tree["chosen"]]["actions"])
    # A later tree may replace the suffix. Its prefix must agree through the next root.
    if not applied or not choice.startswith(applied):
        raise ValueError("Selected search controls disagree with the live game")
    return tuple(np.asarray(labels, dtype=np.int8).T)


def replay(row: dict, env: Any, sim: Any = None) -> Arrays:
    level = tuple(row["level"])
    controls = decode(row["actions"])
    if hashlib.sha256(bytes(BUTTONS[a] for a in controls)).hexdigest() != row["controls_sha256"]:
        raise ValueError("Live controller trace changed")
    if not idle(env, row["delay"], False) and controls:
        raise ValueError("Inputs after pre-control death")
    trees = row.get("trees", [])
    start_at = row["requested"] + 1
    if row["changed"] and (controls[start_at - 1] != row["forced"] or controls[start_at - 1] == row["intended"]):
        raise ValueError("The scheduled input was not executed")
    if trees and trees[0]["at"] != start_at:
        raise ValueError("Search started before the wrong input")
    ends = [t["at"] for t in trees[1:]] + [len(controls)]
    roots = {t["at"]: (t, n) for t, n in zip(trees, ends, strict=False)}
    if len(roots) != len(trees):
        raise ValueError("Duplicate search root")
    states = []
    values = []
    hazards = []
    frames = 0
    for i, action in enumerate(controls):
        if terminal(env):
            raise ValueError("Inputs after death or clear")
        if i in roots:
            tree, until = roots[i]
            q, risk = verify_tree(env, sim, level, tree, controls[:until])
            values.append(q)
            hazards.append(risk)
        if i in roots or row["clear"] and i >= start_at:
            # Search states on failed paths are value-only, never policy labels.
            states.append(
                (env.ram_buffer().copy(), fixed_length(controls[:i]), action if row["clear"] else -1, i in roots)
            )
        for _ in range(FRAME_SKIP):
            env.step_raw(BUTTONS[action])
            frames += 1
            if terminal(env):
                break
    if row["outcome"] != End.EARLY:
        check_end(env, level, row, frames)
    if row["clear"] != (row["outcome"] == End.WIN) or len(values) != len(roots):
        raise ValueError("Inconsistent winner or missing root")
    return {
        "ram": np.asarray([s[0] for s in states], dtype=np.uint8).reshape(-1, 2048),
        "previous": np.asarray([s[1] for s in states], dtype=np.uint8).reshape(-1, HISTORY),
        "target": np.asarray([s[2] for s in states], dtype=np.int8),
        "root": np.asarray([s[3] for s in states], dtype=bool),
        "value": np.asarray(values, dtype=np.int8).reshape(-1, N),
        "risk": np.asarray(hazards, dtype=np.int8).reshape(-1, N),
    }


def combine(blocks: list[Arrays]) -> Arrays:
    if not blocks:
        raise ValueError("Empty replay")
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def review_game(job: tuple[Path, dict, str]) -> Arrays:
    folder, meta, parent = job
    path = folder / meta["file"]
    if digest(path) != meta["digest"]:
        raise ValueError(f"Corrupt self-play record {path}")
    row = read(path)
    if row["policy_sha256"] != parent or len(row["trees"]) != sum(bool(t["branches"]) for t in row["trees"]):
        raise ValueError("Wrong checkpoint or empty search")
    level = tuple(row["level"])
    return replay(row, start(level), start(level))


def store_arrays(target: Path, arrays: Arrays, key: dict) -> None:
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(target)
    save(target.with_suffix(".json"), {"config": key, "sha256": digest(target)})


def cached(target: Path, key: dict) -> bool:
    meta = target.with_suffix(".json")
    if not target.is_file() or not meta.is_file():
        return False
    saved = read(meta)
    return saved["config"] == key and saved["sha256"] == digest(target)


def prepare(folder: Path, workers: int) -> Path:
    game = folder / "games"
    results = read(game / "attempts.json")
    config = read(game / "run.json")
    if len(config["jobs"]) != len(results) or len({r["file"] for r in results}) != len(results):
        raise ValueError("Missing or repeated self-play game")
    target = folder / "training.npz"
    key = {"manifest": digest(game / "run.json"), "attempts": digest(game / "attempts.json"), "horizon": RISK_STEPS}
    if not cached(target, key):
        jobs = [(game, r, config["checkpoint"]) for r in results]
        blocks = []
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            for block in pool.map(review_game, jobs):
                blocks.append(block)
                if len(blocks) % 64 == 0:
                    print("Replayed", len(blocks), "of", len(jobs), flush=True)
        data = combine(blocks)
        store_arrays(target, data, key)
        print("Verified", len(data["risk"]), "roots", int((data["target"] >= 0).sum()), "winning decisions", flush=True)
    return target


def review_clean(row: dict) -> Arrays:
    return replay(row, start(tuple(row["level"])))


def campaign(path: Path, delay: int, render: bool, *, responses: Responses | None = None) -> list[dict]:
    model = checkpoint(path, digest(path))
    env = power_on()
    rows = []
    for i, level in enumerate(LEVELS):
        entry = enter_level(env, level, render)
        from mario_rl.training.interventions import Trial

        job = Trial(level, delay if not i else 0)
        row = roll(model, level, [env], 2600, trials=[job], render=render, responses=responses)[0]
        rows.append(row | {"entry_frames": entry})
        if not row["clear"]:
            break
    return rows


def clean_replay(path: Path, folder: Path, workers: int) -> Path:
    file = folder / "clean.json"
    target = folder / "preservation.npz"
    key = {"policy": digest(path), "clean": digest(file)}
    if cached(target, key):
        return target
    runs = read(file)
    if runs["config"]["checkpoint"] != key["policy"]:
        raise ValueError("Clean rehearsal was played by another policy")
    clean = [r for r in runs["rows"] if r["clear"] and r["requested"] < 0]
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        blocks = list(pool.map(review_clean, clean))
    for delay in (0, 1):
        episodes = campaign(path, delay, True)
        save(folder / f"campaign-{delay}.json", episodes)
        env = power_on()
        for row in episodes:
            if not row["clear"]:
                break
            enter_level(env, tuple(row["level"]), False)
            blocks.append(replay(row, env))
    combined = combine(blocks)
    print("Clean rehearsal", len(blocks), "stages", len(combined["ram"]), "decisions", flush=True)
    if not blocks or (combined["target"] < 0).any():
        raise ValueError("No clean winning actions")
    store_arrays(target, combined, key)
    return target
