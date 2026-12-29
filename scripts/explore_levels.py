"""Find successful experiences by returning to novel states and exploring again.

PYTHONPATH=build/fceumm-headless:. python scripts/explore_levels.py --output runs/explore
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import probe_finish
from mario_rl.environment.fceumm import start

if TYPE_CHECKING:
    from mario_single_env import MarioSingleEnv


@dataclass(frozen=True, slots=True)
class Cell:
    x: int
    actions: bytes
    state: tuple[np.ndarray, ...]


def can_resume(env: MarioSingleEnv) -> bool:
    # The binding still reports control while falling below the last visible scanline.
    return env.player_state == 8 and env.y_pos >= 16


class Starts:
    def __init__(self, level: tuple[int, int], delays: list[int], initial: np.ndarray | None = None) -> None:
        self.level = level
        self.envs = [start(level, initial) for _ in delays]
        for env, delay in zip(self.envs, delays, strict=True):
            if not idle(env, delay):
                raise ValueError(f"{level} ended before control at delay {delay}")
        self.decisions = 0

    def advance(self, action: int) -> bool:
        for env in self.envs:
            if not env.done:
                self.decisions += 1
                if advance(env, action) and not env.flag_get:
                    return True
            if (env.world, env.stage) != self.level:
                return True
        return all(env.done for env in self.envs)

    def complete(self) -> bool:
        return all(probe_finish(env, self.level)[0] for env in self.envs)

    def together(self) -> bool:
        anchor = self.envs[0]
        return all(
            not env.done
            and can_resume(env)
            and abs(position(env) - position(anchor)) <= 24
            and abs(env.y_pos - anchor.y_pos) <= 32
            for env in self.envs
        )

    def restore(self, cell: Cell) -> None:
        for env, state in zip(self.envs, cell.state, strict=True):
            env.load_state(state)


class Archive:
    def __init__(self) -> None:
        self.cells: dict[int, dict[tuple[int, int, int], Cell]] = {}
        self.frontier: dict[int, Cell] = {}

    def add(self, starts: Starts, ram: np.ndarray, actions: bytearray, rng: random.Random) -> None:
        # Water and underground starts can still be falling at the first decision.
        if actions and not starts.together():
            return
        env = starts.envs[0]
        # 0x750 holds the destination of the next pipe. The current room stays
        # constant while scrolling past optional pipes.
        area = (int(ram[0x74E]) << 5) | int(ram[0x74F])
        x = position(env)
        cells = self.cells.setdefault(area, {})
        key = (x // 32, env.y_pos // 32, int(ram[0x1D]))
        old = cells.get(key)
        farther = area not in self.frontier or x > self.frontier[area].x
        if not farther and old and len(actions) >= len(old.actions) and rng.random() > 0.1:
            return
        cell = Cell(x, bytes(actions), tuple(e.save_state() for e in starts.envs))
        # A first run can advance within the spawn cell until it is too late to jump.
        if old is None or old.actions:
            cells[key] = cell
        if farther:
            self.frontier[area] = cell

    def choose(self, rng: random.Random) -> Cell:
        area = rng.choice(list(self.cells))
        if rng.random() < 0.16:
            return self.frontier[area]
        cells = self.cells[area]
        margin = rng.choice((96, 192, 256, 384, 512, 1024))
        minimum = self.frontier[area].x - margin
        landed = rng.random() < 0.4
        candidates = [c for (_, _, motion), c in cells.items() if c.x >= minimum and (not landed or motion == 0)]
        return rng.choice(candidates or [self.frontier[area]])


def pipe_entrance(env: MarioSingleEnv, ram: np.ndarray) -> bool:
    if env.player_state != 8 or ram[0x1D] != 0:
        return False
    row = int(ram[0xCE]) // 16
    if row >= 13:
        return False
    col = (position(env) + 8) // 16
    offset = 0x500 + (col // 16 % 2) * 208 + row * 16 + col % 16
    return ram[offset] in (0x10, 0x11)


def burst(ram: np.ndarray, rng: random.Random, previous: int) -> tuple[int, int]:
    if ram[0x74E] == 0:
        return rng.choice((3, 3, 3, 4, 4, 4, 2, 0, 5)), rng.randint(1, 6)
    if rng.random() < 0.1:
        return 3, rng.randint(10, 36)
    if rng.random() < 0.14:
        return rng.choice((0, 1, 2, 5, 6)), rng.randint(1, 6)
    if previous in (2, 4, 5) and rng.random() < 0.88:
        return 3, rng.randint(1, 5)
    if rng.random() < 0.75:
        return 4, rng.randint(3, 13)
    return 3, rng.randint(1, 7)


def search(
    level: tuple[int, int],
    budget: int,
    seed: int,
    delays: list[int],
    pipes: bool | None = None,
    resume: Path | None = None,
    prior: Path | None = None,
    initial: np.ndarray | None = None,
) -> dict:
    started = time.monotonic()
    if pipes is None:
        pipes = level == LEVELS[-1]
    rng = random.Random(seed)
    starts = Starts(level, delays, initial)
    env = starts.envs[0]
    ram = env.ram_buffer()
    prefix = bytearray()
    if resume:
        record = json.loads(resume.read_text())
        if tuple(record["level"]) != level or record["delay"] != delays[0]:
            raise ValueError("This prefix belongs to a different start")
        prefix.extend(max(record["prefixes"].values(), key=len))
        if any(starts.advance(a) for a in prefix) or not starts.together():
            raise ValueError("Prefix ended the episode")
    archive = Archive()
    archive.add(starts, ram, prefix, rng)
    used = deaths = 0
    solution = None
    if prior:
        record = json.loads((prior / f"{level[0]}-{level[1]}.json").read_text())
        route = record["actions"] or max(record["prefixes"].values(), key=len)
        for action in route:
            prefix.append(action)
            if starts.advance(action):
                if starts.complete():
                    solution = list(prefix)
                break
            if len(prefix) % 4 == 0:
                archive.add(starts, ram, prefix, rng)
    while used < budget and solution is None:
        cell = archive.choose(rng)
        starts.restore(cell)
        actions = bytearray(cell.actions)
        remaining = min(rng.randint(30, 75), budget - used)
        while remaining > 0:
            action, length = burst(ram, rng, actions[-1] if actions else 0)
            for _ in range(min(length, remaining)):
                if pipes and pipe_entrance(env, ram) and rng.random() < 0.8:
                    action = 7
                if env.player_state != 8:
                    action = 0
                actions.append(action)
                used += 1
                remaining -= 1
                if starts.advance(action):
                    if starts.complete():
                        solution = list(actions)
                    else:
                        deaths += 1
                    remaining = 0
                    break
                # Count pipe travel against the total budget, but keep the branch until control returns.
                if env.player_state != 8:
                    remaining = min(remaining + 1, budget - used)
            else:
                archive.add(starts, ram, actions, rng)
    lengths = {}
    if solution is not None:
        for delay in delays:
            env.reset(*level)
            if initial is not None:
                env.load_state(initial)
            if not idle(env, delay):
                raise ValueError(f"{level} ended before control at delay {delay}")
            for i, action in enumerate(solution, 1):
                if advance(env, action):
                    lengths[delay] = i
                    break
            if not probe_finish(env, level)[0]:
                raise RuntimeError(f"Non-reproducible clear {level} delay {delay} at x={position(env)}")
    return {
        "level": level,
        "seed": seed,
        "delay": delays[0],
        "lengths": lengths,
        "pipes": pipes,
        "decisions": starts.decisions,
        "deaths": deaths,
        "seconds": round(time.monotonic() - started, 2),
        "actions": solution,
        "frontier": {hex(a): c.x for a, c in archive.frontier.items()},
        "prefixes": {} if solution else {hex(a): list(c.actions) for a, c in archive.frontier.items()},
    }


def campaign(args: argparse.Namespace) -> None:
    env = power_on()
    resume = args.resume
    initial_delay = args.delays[0]
    for i, level in enumerate(LEVELS):
        enter_level(env, level, title_wait=args.title_wait)
        delay = initial_delay if i == 0 else 0
        name = f"{level[0]}-{level[1]}"
        path = args.output / f"{name}.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        if record and (
            not record.get("campaign")
            or record.get("campaign_delay", 0) != initial_delay
            or record.get("title_wait", 0) != args.title_wait
        ):
            raise ValueError(f"{path} belongs to a different start")
        if not record.get("actions"):
            record = search(
                level,
                args.budget,
                args.seed + i,
                [delay],
                args.pipes,
                resume,
                args.prior,
                env.save_state(),
            )
            record.update(campaign=True, campaign_delay=initial_delay, title_wait=args.title_wait)
            resume = None
            path.write_text(json.dumps(record) + "\n")
        if not record["actions"]:
            raise RuntimeError(f"No route through {level} after {record['decisions']} decisions")
        if not idle(env, delay):
            raise RuntimeError(f"{level} ended before control at delay {delay}")
        for action in record["actions"]:
            if advance(env, action):
                break
        if not probe_finish(env, level)[0]:
            raise RuntimeError(f"Failed to reproduce {level} at x={position(env)}")
        print(name, len(record["actions"]), record.get("decisions"), position(env), env.life, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--delays", type=int, nargs="+", default=[0], help="Require a clear from each idle-frame delay")
    parser.add_argument("--prior", type=Path, help="Warm up the archive with previously found routes")
    parser.add_argument("--campaign", action="store_true", help="Carry the game state through all 32 levels in order")
    parser.add_argument("--title-wait", type=int, default=0, help="Extra frames before pressing Start in a campaign")
    parser.add_argument("--pipes", action="store_true", default=None, help="Try vertical pipes outside 8-4 too")
    parser.add_argument("--resume", type=Path, help="Restart exploration from a saved frontier")
    parser.add_argument("--levels", nargs="+", help="e.g. 1-1 2-1 (default all 32)")
    args = parser.parse_args()
    if args.resume and args.prior:
        parser.error("Choose either --prior for the archive or --resume to start at a single frontier")
    if any(d < 0 for d in args.delays) or len(set(args.delays)) != len(args.delays):
        parser.error("Delays must be distinct and nonnegative")
    if args.title_wait < 0 or (args.title_wait and not args.campaign):
        parser.error("--title-wait requires --campaign and a nonnegative frame count")
    levels = [tuple(map(int, lv.split("-"))) for lv in args.levels] if args.levels else LEVELS
    args.output.mkdir(exist_ok=True, parents=True)
    if args.campaign:
        if args.levels or len(args.delays) != 1:
            parser.error("--campaign requires all levels in order and one starting delay per output directory")
        campaign(args)
        return
    errors = []
    with ProcessPoolExecutor(args.workers) as pool:
        tasks = [
            pool.submit(
                search,
                level,
                args.budget,
                args.seed + LEVELS.index(level),
                args.delays,
                args.pipes,
                args.resume,
                args.prior,
            )
            for level in levels
        ]
        for task in as_completed(tasks):
            try:
                result = task.result()
            except Exception as error:
                errors.append(error)
                print(f"Search failed: {error}", flush=True)
                continue
            w, s = result["level"]
            name = f"{w}-{s}"
            path = args.output / f"{name}.json"
            path.write_text(json.dumps(result) + "\n")
            length = len(result["actions"] or [])
            print(name, length, result["decisions"], result["frontier"], result["seconds"], flush=True)
    if errors:
        raise ExceptionGroup("Level search failed", errors)


if __name__ == "__main__":
    main()
