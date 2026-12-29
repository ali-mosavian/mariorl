"""Run a one-life policy with learned opening waits. The controller reads the game's RNG bytes as timing cues."""

from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from mario_rl.core.level_rates import LevelRates
from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import StartIgnored
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import position
from mario_rl.environment.level_reward import discounted_return
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import roll
from mario_rl.models.level_policy import HISTORY
from mario_rl.training.interventions import Level
from mario_rl.training.recovery_eval import checkpoint
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv

CAP = 1100
MAX_WAIT = 175
SIGNAL = slice(0x7A7, 0x7AE)


@dataclass(frozen=True, slots=True)
class Launch:
    cues: dict[Level, frozenset[bytes]]
    first: bytes
    waits: dict[bytes, frozenset[int]]

    @classmethod
    def parse(cls, data: dict) -> Launch:
        groups = data["cues"]
        if set(groups) != {"0", "2"} or not 1 <= data["first_button"] < len(BUTTONS):
            raise ValueError("Invalid opening controller")
        cues = {
            LEVELS[int(index)]: frozenset(bytes.fromhex(value) for value in encoded)
            for index, encoded in groups.items()
        }
        for group in cues.values():
            if not group or any(len(value) != SIGNAL.stop - SIGNAL.start for value in group):
                raise ValueError("Invalid launch cue")
        waits = {bytes.fromhex(k): frozenset(v) for k, v in data.get("waits", {}).items()}
        if "waits" in data and (
            waits.keys() != cues[LEVELS[2]]
            or any(not v or any(type(t) is not int or not 0 <= t <= MAX_WAIT for t in v) for v in waits.values())
        ):
            raise ValueError("Invalid launch wait interval")
        return cls(cues, bytes([data["first_button"]]), waits)


def begin(env: Any, level: Level, launch: Launch) -> tuple[int, bytes]:
    if level not in launch.cues:
        return 0, b""
    for count in range(MAX_WAIT + 1):
        cue = env.ram_buffer()[SIGNAL].tobytes()
        # A matching RNG phase alone can still change the end-of-level fireworks.
        if cue in launch.cues[level] and (cue not in launch.waits or count in launch.waits[cue]):
            return count, launch.first if level == LEVELS[0] else b""
        if count == MAX_WAIT:
            break
        if not idle(env, FRAME_SKIP, True):
            raise RuntimeError("Death before the launch cue")
    return MAX_WAIT, b""


@lru_cache(maxsize=1)
def load_pair(parent: Path, base_sha: str, trained: Path, tail_sha: str) -> tuple:
    return checkpoint(parent, base_sha), checkpoint(trained, tail_sha)


def play(job: tuple) -> dict:
    parent, folder, config, delay = job
    base, tail = load_pair(parent, config["parent"], folder / "trained/ram.pt", config["checkpoint"])
    launch = Launch.parse(config["launch"])
    start = time.process_time()
    env = power_on()
    data = []
    elapsed = 0
    for i, level in enumerate(LEVELS):
        try:
            entry = enter_level(env, level, True, title_wait=delay)
        except StartIgnored as err:
            return {
                "wait": delay,
                "wins": 0,
                "elapsed": err.elapsed,
                "stages": [],
                "outcome": "start_ignored",
                "cpu": time.process_time() - start,
            }
        elapsed += entry
        x = position(env)
        held, first = begin(env, level, launch)
        # The opening network expects an idle history including the interval after Start.
        past = bytes(HISTORY) if first else b""
        stage = roll(
            base if i < 3 else tail,
            level,
            [env],
            CAP - held,
            prefix=past,
            overrides=[first] if first else None,
            render=True,
        )[0]
        won = stage["outcome"] == End.WIN
        ended = stage["outcome"] in {End.WIN, End.DEATH, End.TIMEOUT}
        duration = held * FRAME_SKIP + stage["frames"] + stage["ending_frames"]
        data.append(
            {
                **stage,
                "entry_frames": entry,
                "arrival": elapsed,
                "release": elapsed + held * FRAME_SKIP,
                "level": level,
                "hold": held,
                "duration": duration,
                "return": discounted_return(held + len(stage["actions"]), won, terminal=ended, start_x=x),
                "won": won,
            }
        )
        elapsed += duration
        if not won:
            break
    return {
        "wait": delay,
        "wins": sum(s["won"] for s in data),
        "elapsed": elapsed,
        "stages": data,
        "cpu": time.process_time() - start,
    }


def evaluate(parent: Path, folder: Path, output: Path, waits: list[int], workers: int) -> None:
    if not waits or min(waits) < 0 or len(set(waits)) != len(waits):
        raise ValueError("Use unique, nonnegative title waits")
    fit = read(folder / "trained/fit.json")
    launch = folder / "launch.json"
    if digest(launch) != read(folder / "option-search.json")["policy_sha256"]:
        raise ValueError("Launch controller changed since training")
    config = {"parent": fit["parent"], "checkpoint": fit["checkpoint"], "launch": read(launch)}
    Launch.parse(config["launch"])
    if digest(parent) != config["parent"] or digest(folder / "trained/ram.pt") != config["checkpoint"]:
        raise ValueError("Weights differ from the training run")
    output.mkdir(parents=True, exist_ok=True)
    spec = output / "config.json"
    if spec.exists() and read(spec) != config:
        raise ValueError("Different policy already evaluated here")
    save(spec, config)
    paths = {d: output / f"{d:03d}.json" for d in waits}
    jobs = [(parent, folder, config, d) for d, path in paths.items() if not path.exists()]
    rates = LevelRates()
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for record in pool.map(play, jobs):
            save(paths[record["wait"]], record)
            if record["stages"]:
                print("Title wait", record["wait"], "cleared", record["wins"], "/", len(LEVELS), flush=True)
            else:
                print("Title wait", record["wait"], record["outcome"], flush=True)
    rows = []
    for d, path in paths.items():
        r = read(path)
        if r["wait"] != d:
            raise ValueError("Wrong saved title wait")
        for stage in r["stages"]:
            trace = "0" * stage["hold"] + stage["actions"]
            rates.record(tuple(stage["level"]), stage["won"], sequence=hashlib.sha256(trace.encode()).hexdigest())
        rows.append(
            {
                "title_wait": d,
                "started": int(bool(r["stages"])),
                "wins": r["wins"],
                "finished": int(r["wins"] == len(LEVELS)),
                "frames": r["elapsed"],
                "cpu": r["cpu"],
            }
        )
    write_csv(output / "games.csv", rows)
    rates.write(output / "levels.csv")
    print(
        "Completed campaigns",
        sum(r["finished"] for r in rows),
        "/",
        len(rows),
        "started",
        sum(r["started"] for r in rows),
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pretrained", type=Path)
    p.add_argument("experiment", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--title-waits", type=int, nargs="+", default=[0])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(1)
    evaluate(a.pretrained, a.experiment, a.output, a.title_waits, a.workers)


if __name__ == "__main__":
    main()
