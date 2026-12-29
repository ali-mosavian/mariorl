"""Paired, fixed-budget emulator MCTS. Verify winning controls from fresh level starts.

python -m scripts.compare_mcts --weights path/to/ram.pt --output runs/paired --workers 4
Use --delay 1 to perturb the initial state by one raw frame. Each arm gets the full
budget even after solving a level. The first successful path sets its time to goal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mario_rl.environment.fceumm import BUTTONS, FRAME_SKIP, LEVELS, position, start, terminal
from mario_rl.environment.fceumm import probe_finish
from mario_rl.mcts import MCTSConfig, MCTSExplorer
from mario_rl.models.level_policy import HISTORY, load_policy, policy_inputs
from scripts.evaluate_levels import confirm_finish
from scripts.explore_levels import burst, pipe_entrance

CHUNK = 10
DEPTH = 3
WIDTH = 7
PER_PLAN = 16
POLICY_MIX = 0.70
Level = tuple[int, int]


@dataclass(slots=True, frozen=True)
class Snapshot:
    state: np.ndarray
    ram: np.ndarray
    actions: bytes
    x: int
    room: tuple[int, int]
    path: tuple[int, ...] = ()
    done: bool = False
    won: bool = False


def snapshot(env: Any, actions: bytes, path: tuple[int, ...] = (), done: bool = False, won: bool = False) -> Snapshot:
    ram = env.ram_buffer().copy()
    return Snapshot(env.save_state(), ram, actions, position(env), (int(ram[0x74E]), int(ram[0x74F])), path, done, won)


def history(actions: bytes) -> np.ndarray:
    rows = np.zeros((HISTORY, len(BUTTONS)), dtype=np.float32)
    tail = np.frombuffer(actions[-HISTORY:], dtype=np.uint8)
    if len(tail):
        rows[np.arange(HISTORY - len(tail), HISTORY), tail] = 1.0
    return rows


def learned(model: Any, ram: np.ndarray, previous: np.ndarray) -> int:
    inputs = policy_inputs(model, ram, previous)
    q = model(torch.from_numpy(inputs[None]), torch.from_numpy(previous[None]))
    return int(q.argmax().item())


def outcome(env: Any, level: Level, meter: ChunkEnv | None = None) -> tuple[bool, bool]:
    if (env.world, env.stage) != level:
        return True, False
    if not terminal(env):
        return False, False
    won, frames = probe_finish(env, level)
    if meter is not None:
        meter.frames += frames
    return True, won


def verify(level: Level, delay: int, controls: bytes, render: bool) -> dict:
    env = start(level)
    step = env.step_raw_render if render else env.step_raw
    for _ in range(delay):
        step(0)
    digest = hashlib.blake2b(digest_size=16)
    for i, action in enumerate(controls, 1):
        for _ in range(FRAME_SKIP):
            step(BUTTONS[action])
            digest.update(env.ram_buffer())
            if terminal(env):
                break
        if terminal(env) or (env.world, env.stage) != level:
            if not env.flag_get or i != len(controls):
                raise ValueError((level, i, env.flag_get, len(controls)))
            x = position(env)
            endpoint = hashlib.sha256(env.ram_buffer()).hexdigest()
            cleared, reason, finish_frames = confirm_finish(env, level, render)
            if not cleared:
                raise ValueError((level, reason))
            return {
                "reason": reason,
                "decisions": i,
                "x": x,
                "ram": digest.hexdigest(),
                "endpoint": endpoint,
                "finish_frames": finish_frames,
            }
    raise ValueError(("No terminal flag", level, len(controls)))


class ChunkEnv:
    """One MCTS action is one of seven proposals. A slot is deterministic at a given node."""

    def __init__(self, env: Any, level: Level, model: Any, seed: int) -> None:
        self.env = env
        self.level = level
        self.model = model
        self.seed = seed
        self.probs = np.full(WIDTH, 1 / WIDTH, dtype=np.float64)
        if model is not None:
            self.probs *= 1 - POLICY_MIX
            self.probs[0] += POLICY_MIX
        self.frames = self.decisions = self.inferences = self.hits = 0
        self.finished = self.simulated_decisions = self.deaths = 0

    @property
    def unwrapped(self) -> ChunkEnv:
        return self

    def begin(self, state: Snapshot, index: int) -> None:
        self.root = self.current = Snapshot(state.state, state.ram, state.actions, state.x, state.room)
        self.index = index
        self.cache: dict[tuple[int, ...], Snapshot] = {}
        self.ends: list[Snapshot] = []
        self.end_at: list[int] = []
        np.random.seed((self.seed * 65537 + index) & 0xFFFFFFFF)

    def get_action_probs(self, obs: np.ndarray) -> np.ndarray:
        return self.probs

    def get_action(self, obs: np.ndarray) -> int:
        return int(np.random.choice(WIDTH, p=self.probs))

    def get_value(self, obs: np.ndarray) -> float:
        raise AssertionError("This test uses no learned value bootstrap")

    def dump_state(self) -> Snapshot:
        return self.current

    def load_state(self, state: Snapshot) -> None:
        self.current = state
        self.env.load_state(state.state)

    def expand(self, slot: int, path: tuple[int, ...]) -> Snapshot:
        parent = self.current
        env = self.env
        ram = env.ram_buffer()
        actions = bytearray(parent.actions)
        guided = self.model is not None and slot == 0
        previous = history(parent.actions) if guided else None
        rng = random.Random(f"{self.seed}/{self.index}/{path}")
        repeat = 0
        for _ in range(CHUNK):
            if guided:
                action = learned(self.model, ram, previous)
                self.inferences += 1
                previous[:-1] = previous[1:]
                previous[-1] = 0
                previous[-1, action] = 1
            else:
                if repeat == 0:
                    action, repeat = burst(ram, rng, actions[-1] if actions else 0)
                repeat -= 1
                if pipe_entrance(env, ram) and rng.random() < 0.8:
                    action = 7
                if env.player_state != 8:
                    action = 0
            actions.append(action)
            self.decisions += 1
            for _ in range(FRAME_SKIP):
                env.step_raw(BUTTONS[action])
                self.frames += 1
                if terminal(env):
                    break
            done, won = outcome(env, self.level, self)
            if done:
                break
        return snapshot(env, bytes(actions), path, done, won)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert not self.current.done and len(self.current.path) < DEPTH
        path = self.current.path + (action,)
        if path in self.cache:
            self.load_state(self.cache[path])
            self.hits += 1
        else:
            self.current = self.cache[path] = self.expand(action, path)
        node = self.current
        horizon = len(path) == DEPTH and not node.done
        reward = 0.0
        if node.done or horizon:
            self.ends.append(node)
            self.finished += 1
            self.end_at.append(self.finished)
            self.simulated_decisions += len(node.actions) - len(self.root.actions)
            if node.done:
                reward = 1.0 if node.won else -1.0
                self.deaths += int(not node.won)
            elif node.room != self.root.room:
                reward = 0.8
            else:
                reward = math.tanh((node.x - self.root.x) / 200.0)
        return node.ram, reward, node.done, horizon, {"flag_get": node.won}


def retained_steps(length: int, stall: int, rewinds: int) -> int:
    # A rewind confined to the stalled suffix keeps the player at the same obstacle.
    rewind = stall + 2 + rewinds % 5
    return max(1, length - rewind)


@torch.inference_mode()
def search(level: Level, delay: int, model: Any, seed: int, budget: int) -> dict:
    env = start(level)
    for _ in range(delay):
        env.step_raw(0)
    origin = snapshot(env, b"")
    sim = ChunkEnv(env, level, model, seed)
    config = MCTSConfig(
        num_simulations=PER_PLAN,
        max_rollout_depth=DEPTH - 1,
        discount=1.0,
        rollout_policy="policy",
        value_source="rollout",
        use_prior=True,
        sequence_length=DEPTH,
    )
    tree = MCTSExplorer(config, sim, sim, WIDTH)
    route = [origin]
    first = None
    peak = origin.x
    solved = rewinds = stall = 0
    depth_counts = [0] * (DEPTH + 1)
    root_choices = [0] * WIDTH
    initial = hashlib.sha256(origin.ram).hexdigest()
    begin = time.monotonic()
    cpu = time.process_time()
    if budget <= 0 or budget % PER_PLAN or delay < 0:
        raise ValueError(f"Budget must be a positive multiple of {PER_PLAN} and delay must be nonnegative")
    for turn in range(budget // PER_PLAN):
        anchor = route[-1]
        sim.begin(anchor, turn)
        result = tree.explore(sim, anchor.ram)
        root = result.root
        assert root.visits == result.stats["total_child_visits"] == len(sim.ends) == PER_PLAN
        assert len(root.children) == WIDTH
        assert sim.current is sim.root and sim.env.ram_buffer().tobytes() == anchor.ram.tobytes()
        depth_counts[result.stats["tree_depth"]] += 1
        peak = max(peak, *(state.x for state in sim.cache.values()))
        goal = next(((s, k) for s, k in zip(sim.ends, sim.end_at, strict=True) if s.won), None)
        if goal:
            win, found = goal
            assert sim.cache[tuple(result.best_sequence)].won
            if first is None:
                first = {
                    "at": found,
                    "actions": list(win.actions),
                    "end_x": win.x,
                    "endpoint": hashlib.sha256(win.ram).hexdigest(),
                }
            solved += 1
            route = [origin]
            stall = 0
            continue
        candidates = [child for child in root.children if not child.state.done and child.value > -1.0]
        if candidates:
            chosen = max(candidates, key=lambda child: (child.visits, child.value))
            node = chosen.state
            route.append(node)
            root_choices[chosen.action] += 1
            stall = 0 if node.room != anchor.room or node.x > anchor.x + 8 else stall + 1
        if not candidates or stall >= 6:
            # Try another branch before the obstacle. Only this tree's own path is available.
            route = route[: retained_steps(len(route), stall, rewinds)]
            rewinds += 1
            stall = 0

    duration = time.monotonic() - begin
    process_seconds = time.process_time() - cpu
    assert tree.get_stats()["total_simulations"] == sim.finished == budget
    assert sim.simulated_decisions <= budget * DEPTH * CHUNK
    assert sim.inferences == 0 if model is None else sim.inferences > 0
    if first is not None:
        first["check"] = verify(level, delay, bytes(first["actions"]), True)
        if first["check"]["x"] != first["end_x"] or first["check"]["endpoint"] != first["endpoint"]:
            raise ValueError(("Search and fresh replay diverged", level))
    return {
        "level": level,
        "delay": delay,
        "seed": seed,
        "arm": "guided" if model is not None else "control",
        "simulations": sim.finished,
        "max_decisions": DEPTH * CHUNK,
        "simulated_decisions": sim.simulated_decisions,
        "real_decisions": sim.decisions,
        "frames": sim.frames,
        "inferences": sim.inferences,
        "cached_steps": sim.hits,
        "rewinds": rewinds,
        "terminated_simulations": sim.deaths,
        "tree_depths": depth_counts,
        "choices": root_choices,
        "initial": initial,
        "clear": bool(first),
        "first": first,
        "finishes": solved,
        "peak": peak,
        "cpu_seconds": process_seconds,
        "seconds": duration,
    }


@lru_cache(maxsize=1)
def checkpoint(weights: Path) -> Any:
    torch.set_num_threads(1)
    return load_policy(str(weights), "cpu")


def worker(job: tuple) -> tuple:
    level, delay, seed, budget, output, guided, weights = job
    arm = "guided" if guided else "control"
    target = output / f"{level[0]}-{level[1]}-{arm}.json"
    if target.exists():
        raise FileExistsError(target)
    r = search(level, delay, checkpoint(weights) if guided else None, seed, budget)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(target)
    return (
        target.stem,
        r["clear"],
        r["first"]["at"] if r["clear"] else "-",
        r["peak"],
        r["finishes"],
        r["real_decisions"],
        round(r["cpu_seconds"], 1),
        round(r["seconds"], 1),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--levels", nargs="+")
    args = parser.parse_args()
    levels = [tuple(map(int, lv.split("-"))) for lv in args.levels] if args.levels else LEVELS
    if args.delay < 0 or args.workers < 1 or args.budget <= 0 or args.budget % PER_PLAN:
        parser.error(f"Use positive worker count, nonnegative delay and positive budget divisible by {PER_PLAN}")
    if len(set(levels)) != len(levels) or not set(levels).issubset(LEVELS):
        parser.error("Expected unique levels from 1-1 to 8-4")
    model_sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        parser.error("Use an empty output directory to avoid mixing experiments")
    manifest = {
        "levels": levels,
        "seed": args.seed,
        "delay": args.delay,
        "budget": args.budget,
        "policy_sha256": model_sha,
        "policy_mix": POLICY_MIX,
        "width": WIDTH,
        "depth": DEPTH,
        "chunk": CHUNK,
        "simulations_per_plan": PER_PLAN,
        "frame_skip": FRAME_SKIP,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    jobs = [
        (lv, args.delay, args.seed + LEVELS.index(lv), args.budget, args.output, guided, args.weights)
        for i, lv in enumerate(levels)
        for guided in (bool(i % 2), not bool(i % 2))
    ]
    print("MCTS", len(jobs), "runs", args.budget, "simulations per run", flush=True)
    print("case, clear, first simulation, max x, finishes, emulated decisions, cpu secs, wall secs", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = [pool.submit(worker, job) for job in jobs]
        for fut in as_completed(results):
            print(*fut.result(), flush=True)


if __name__ == "__main__":
    main()
