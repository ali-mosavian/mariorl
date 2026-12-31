"""Excitebike in the unmodified NES game. Only controller input changes the game state."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from mario_single_env import MarioSingleEnv as Game
from mario_single_env import bike

SHA256 = "372654d4c62d214d92200288611ff176ae1727949c6f012e2fc95bf2452a33d7"
COURSES = tuple((mode, track) for mode in ("A", "B") for track in range(1, 6))
PERIOD = bike.period
LIMIT = 12_000
CLEAN_BONUS = 0.25
# Speed is 8.8 fixed point. Air drag tops out at 60 ticks, mud took at least 103 in the standard races.
SLOWDOWN = 64
# Tilt duration changes the landing angle. A lane change can take a full decision.
STEERING = ((0, 0), (64, 4), (64, 8), (64, 16), (128, 4), (128, 8), (128, 16), (16, 16), (32, 16))
type Action = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Result:
    race: str
    time_cs: int
    rank: int | None
    crashes: int
    overheats: int
    frames: int

    @property
    def won(self) -> bool:
        return self.rank == 1

    @property
    def advances(self) -> bool:
        return self.rank in (1, 2, 3)


@cache
def rom_path() -> str:
    path = Path(os.environ.get("EXCITEBIKE_ROM", "")).expanduser()
    if not path.is_file():
        raise FileNotFoundError("Set EXCITEBIKE_ROM to your Excitebike NES file")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Different ROM ({digest}). Expected {SHA256}")
    return str(path.resolve())


def racing(ram: np.ndarray, state: int) -> bool:
    return ram[0x41] == state and ram[0x4F] == 1 and ram[0x47] == 1 and not ram[0x52]


def start(mode: str, track: int, delay: int = 0, render: bool = False, *, capture_rgb: bool = True) -> Game:
    if (mode, track) not in COURSES or delay < 0:
        raise ValueError((mode, track, delay))
    env = Game(rom_path())
    if not capture_rgb and hasattr(env, "capture_rgb"):
        env.capture_rgb = False
    ram = env.ram_buffer()
    step = env.step_raw_render if render else env.step_raw
    for frame in range(-delay, 1200):
        select = (mode == "B" and frame == 63) or frame in range(177, 177 + 10 * (track - 1), 10)
        step(8 if frame in (120, 240) else 4 if select else 0)
        if frame > 240 and racing(ram, 2):
            if ram[0x43] != track - 1 or ram[0x3F2] != int(mode == "B"):
                raise RuntimeError("Incorrect race selected")
            return env
    raise RuntimeError("Challenge Race did not start")


def next_race(env: Game, track: int, render: bool = False) -> None:
    step = env.step_raw_render if render else env.step_raw
    ram = env.ram_buffer()
    for _ in range(2400):
        step(0)
        if racing(ram, 5) or racing(ram, 2):
            if ram[0x43] != track - 1 or ram[0x46] != 1:
                raise RuntimeError(f"Expected Excitebike track {track}, got {int(ram[0x43]) + 1}")
            return
    raise RuntimeError("Excitebike Race did not start")


def clock_cs(ram: np.ndarray) -> int:
    return int(ram[0x68]) * 6000 + int(ram[0x69]) * 100 + int(ram[0x6A])


def buttons(action: Action, mistake: bool = False) -> bytes:
    throttle, steering = action
    direction, duration = STEERING[steering]
    inputs = bytes([throttle | direction]) * duration + bytes([throttle]) * (PERIOD - duration)
    if mistake:
        tilt = 128 if inputs[0] & 64 else 64
        inputs = bytes([tilt | throttle]) * 4 + inputs[4:]
    return inputs


def finish_reward(rank: int | None, clean: bool) -> float:
    return 1.0 + CLEAN_BONUS * clean if rank == 1 else 0.0


def velocity(r: np.ndarray) -> int:
    return 256 * int(r[0x94]) + int(r[0x90])


@dataclass(slots=True)
class Pace:
    previous: int
    clean: bool = True
    drops: int = 0

    def observe(self, ram: np.ndarray) -> None:
        current = velocity(ram)
        if not ram[0x52] and self.previous - current >= SLOWDOWN:
            self.drops += 1
            self.clean = False
        if ram[0x98] or ram[0x9C] or ram[0x3E0]:
            self.clean = False
        self.previous = current


class Race:
    def __init__(self, env: Game, render: bool = False) -> None:
        self.env = env
        self.step = env.step_raw_render if render else env.step_raw
        self.ram = env.ram_buffer()
        # The two race states alternate even when chaining finals after a win.
        self.state = int(self.ram[0x41])
        self.race = "final" if self.ram[0x46] else "challenge"
        self.crashes = self.overheats = self.frames = 0
        self.pace = Pace(velocity(self.ram))

    @property
    def clean(self) -> bool:
        return self.pace.clean

    @property
    def slowdowns(self) -> int:
        return self.pace.drops

    @property
    def done(self) -> bool:
        return bool(self.ram[0x52]) or self.frames >= LIMIT

    def play(self, inputs: bytes) -> None:
        r = self.ram
        for pad in inputs:
            if self.done:
                break
            crash, hot = r[0x98], r[0x3E0]
            self.step(pad)
            self.pace.observe(r)
            self.frames += 1
            if not crash and r[0x98]:
                self.crashes += 1
            if not hot and r[0x3E0]:
                self.overheats += 1

    def result(self) -> Result:
        r = self.ram
        if not self.done:
            raise RuntimeError("Race still running")
        time = clock_cs(r)
        rank = None
        if r[0x52] == 1 and r[0x57] == 0:
            # The game resolves rank and qualification after crossing the line.
            state = self.state + 1
            for _ in range(1200):
                self.step(0)
                if r[0x41] == state and r[0x40] == 1 and r[0x44] >= 2:
                    rank = int(r[0x53])
                    if not rank or (rank <= 3) != bool(r[0x4B]):
                        raise RuntimeError(f"Inconsistent result {rank} / {r[0x4B]}")
                    break
            else:
                raise RuntimeError("Missing results screen")
        return Result(self.race, time, rank, self.crashes, self.overheats, self.frames)
