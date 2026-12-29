"""Sample a changed four-frame input while the current actor is moving."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.mcts.forecast import motion
from mario_rl.mcts.rollout import decode
from mario_rl.training.interventions import Trial
from mario_rl.training.interventions import read_schedule
from mario_rl.training.interventions import schedule
from mario_rl.training.interventions import seed_for
from mario_rl.training.recovery_data import cached
from mario_rl.training.recovery_data import combine
from mario_rl.training.recovery_data import review_clean
from mario_rl.training.recovery_data import store_arrays
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import evaluate
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_protocol import independent
from mario_rl.training.recovery_protocol import REHEARSAL

REMAINING = 24
DEVELOPMENT_SEED = 291412


def rehearse_late_starts(parent: Path, folder: Path, cfg: dict, workers: int) -> None:
    # The original eight starts ended at 30 frames. Later launches can occur with a shorter button history.
    delays = sorted(set(cfg["train_delays"]) - set(REHEARSAL))[-12:]
    if not delays:
        raise ValueError("No later training starts to preserve")
    base = folder / "baseline"
    rows = evaluate(parent, independent(delays), base / "later", workers)
    if not all(r["clear"] for r in rows):
        raise ValueError("The teacher did not clear the later rehearsal starts")
    original = base / "preservation.npz"
    target = base / "moving-preservation.npz"
    key = {"rehearsal": digest(original), "later": digest(base / "later.json"), "policy": digest(parent)}
    if cached(target, key):
        return
    with np.load(original) as source:
        blocks = [dict(source)]
    with ProcessPoolExecutor(workers) as pool:
        blocks.extend(pool.map(review_clean, rows))
    data = combine(blocks)
    if (data["target"] < 0).any() or data["root"].any():
        raise ValueError("Rehearsal contains a lost game or a search root")
    store_arrays(target, data, key)
    print("Preserving", len(data["target"]), "clean decisions", flush=True)


def moving_trial(row: dict, seed: int, blocked: set[int]) -> Trial | None:
    level = tuple(row["level"])
    delay = row["delay"]
    plan = decode(row["actions"])
    env = start(level)
    if not idle(env, delay, True):
        return None
    candidates = []
    for t, b in enumerate(plan[: 1 - REMAINING]):
        m = motion(env)
        if t not in blocked and env.player_state == 8 and m.x >= 96 * 256 and (abs(m.vx) >= 8 or m.vy):
            candidates.append((t, env.save_state()))
        if advance(env, b):
            raise RuntimeError("The acting policy's forecast ended early during replay")
    rng = random.Random(seed_for(seed, *level, delay))
    rng.shuffle(candidates)
    for t, state in candidates:
        env.load_state(state)
        if advance(env, plan[t]):
            raise RuntimeError("The clean action unexpectedly terminated the forecast")
        goal = motion(env)
        actions = [a for a in range(len(BUTTONS)) if a != plan[t]]
        rng.shuffle(actions)
        for actual in actions:
            env.load_state(state)
            # Select on immediate motion only. A death here remains a failed attempt.
            if advance(env, actual) or motion(env) != goal:
                return Trial(level, delay, t, actual)
    return None


def sample(job: tuple[dict, int, set[int]]) -> tuple[Trial | None, float]:
    begin = time.process_time()
    result = moving_trial(*job)
    return result, time.process_time() - begin


def schedule_work(tasks: list[tuple[dict, int, set[int]]], workers: int) -> tuple[list[Trial | None], float]:
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(sample, tasks))
    return [t for t, _ in results], sum(cpu for _, cpu in results)


def development(parent: Path, folder: Path, cfg: dict, after: int, workers: int) -> list[Trial]:
    path = folder / "moving.json"
    fixed = folder / "movement-protocol.json"
    key = {
        "protocol": digest(folder / "protocol.json"),
        "after": after,
        "seed": DEVELOPMENT_SEED,
        "remaining": REMAINING,
        "training": "Target three in every four exploration games per level. Keep the original intervention if unavailable.",
        "promotion": "Increase combined clears without losing moving clears. Clear all development starts unperturbed, the 32 standard starts and a one-life game.",
    }
    if not fixed.exists():
        if (folder / f"round-{after + 1:03d}" / "unguided.json").exists():
            raise ValueError("The proposed switch would rewrite an existing round")
        starts = independent(cfg["development_delays"])
        rows = evaluate(parent, starts, folder / "baseline" / "unperturbed", workers)
        if not all(row["clear"] for row in rows):
            raise ValueError("The teacher must solve the unperturbed development starts")
        choices, cpu = schedule_work([(r, DEVELOPMENT_SEED, set()) for r in rows], workers)
        jobs = [t for t in choices if t is not None]
        if len(jobs) != len(starts):
            raise ValueError("Incomplete moving development schedule")
        save(path, schedule(jobs))
        save(fixed, {"config": key, "schedule": digest(path), "cpu": cpu})
    spec = read(fixed)
    if spec["config"] != key or digest(path) != spec["schedule"]:
        raise ValueError("Movement schedule or switch round changed")
    jobs = read_schedule(path)
    if [(t.level, t.delay) for t in jobs] != [(t.level, t.delay) for t in independent(cfg["development_delays"])]:
        raise ValueError("Unexpected moving promotion starts")
    return jobs


def mix(jobs: list[Trial], forecasts: Path, seed: int, workers: int) -> tuple[list[Trial], int, float]:
    file = forecasts.with_name("movement.json")
    key = {
        "seed": seed,
        "forecast": digest(forecasts),
        "original": hashlib.sha256(json.dumps([asdict(t) for t in jobs]).encode()).hexdigest(),
    }
    if not file.exists():
        rows = {(tuple(r["level"]), r["delay"]): r for r in read(forecasts)["rows"]}
        order = defaultdict(list)
        blocked = defaultdict(set)
        for i, t in enumerate(jobs):
            order[t.level].append(i)
            blocked[t.level, t.delay].add(t.at)
        slots = {}
        for level, indices in order.items():
            rng = random.Random(seed_for(seed, *level))
            rng.shuffle(indices)
            for i in indices[: len(indices) * 3 // 4]:
                t = jobs[i]
                coord = (level, t.delay)
                slots[i] = (rows[coord], seed_for(seed, i), blocked[coord])
        proposals, cpu = schedule_work(list(slots.values()), workers)
        selected = jobs.copy()
        changed = []
        for i, replacement in zip(slots, proposals, strict=True):
            if replacement is None:
                continue
            coord = (replacement.level, replacement.delay)
            if replacement.at in blocked[coord]:
                continue
            blocked[coord].add(replacement.at)
            selected[i] = replacement
            changed.append(i)
        save(file, {"config": key, "slots": changed, "cpu": cpu, "jobs": [asdict(t) for t in selected]})
    data = read(file)
    if data["config"] != key:
        raise ValueError("Moving exploration uses a different actor or schedule")
    trials = [Trial(**(r | {"level": tuple(r["level"])})) for r in data["jobs"]]
    if len(trials) != len(jobs) or len({t.name for t in trials}) != len(trials):
        raise ValueError("Incomplete or repeated movement trials")
    for i, (old, new) in enumerate(zip(jobs, trials, strict=True)):
        if (old.level, old.delay) != (new.level, new.delay) or (i not in data["slots"] and old != new):
            raise ValueError("Moving exploration changed the original start")
    return trials, len(data["slots"]), data["cpu"]
