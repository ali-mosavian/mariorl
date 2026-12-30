"""Real NES frames and one-life level transitions. Search owns all snapshot restores."""

from __future__ import annotations

import hashlib
import os
from functools import cache
from pathlib import Path

from mario_single_env import MarioSingleEnv as Game

type Level = tuple[int, int]
LEVELS = tuple((w, s) for w in range(1, 9) for s in range(1, 5))
BUTTONS = (0, 128, 129, 130, 131, 1, 64, 32)
FRAME_SKIP = 4
ROM_SHA256 = "ec299b990e8bfee8ba46e3f61d63b2e1ae5b8a2e431de84e2e4bbd692dc53586"


@cache
def rom_path() -> str:
    path = Path(os.environ.get("MARIO_ROM", "")).expanduser()
    if not path.is_file():
        raise FileNotFoundError("Set MARIO_ROM to the path of your Super Mario Bros. NES file")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ROM_SHA256:
        raise ValueError(f"Different ROM ({digest}). Expected {ROM_SHA256}")
    return str(path.resolve())


def power_on() -> Game:
    return Game(rom_path())


def start(level: Level) -> Game:
    env = power_on()
    env.reset(*level)
    if (env.world, env.stage) != level or terminal(env) or env.player_state != 8:
        raise RuntimeError(f"Invalid starting state for {level}")
    return env


def enter_level(env: Game, level: Level, render: bool = False) -> int:
    frame = env.step_raw_render if render else env.step_raw
    ram = env.ram_buffer()
    before = 0
    if level == LEVELS[0]:
        before = 65
        for _ in range(before):
            frame(0)
        frame(8)  # Start
        before += 1
    for i in range(2400):
        frame(0)
        if env.is_dead or env.is_dying:
            raise RuntimeError(f"Death before {level}")
        # The title screen and pipe entrance can both show the player before control starts.
        if (
            (env.world, env.stage) == level
            and ram[0x770] == 1
            and ram[0x772] == 3
            and env.player_state == 8
            and 0 < env.time <= 400
        ):
            frame(0)
            return before + i + 2
    raise RuntimeError(f"Expected {level}, reached {(env.world, env.stage)}")


def signed_x(x: int) -> int:
    # A wrong passage in a looping castle can scroll the camera left of the level origin.
    return x - 0x10000 if x >= 0x8000 else x


def position(env: Game) -> int:
    return signed_x(int(env.x_pos))


def terminal(env: Game) -> bool:
    # In a power-on game the binding's done property only checks for game over.
    return env.flag_get or env.is_dead or env.is_dying


def confirm_finish(env: Game, level: Level, render: bool) -> tuple[bool, str, int]:
    if not env.flag_get or (env.world, env.stage) != level or env.is_dead or env.is_dying:
        return False, "no flag", 0
    ram = env.ram_buffer()
    expected = None if level == LEVELS[-1] else LEVELS[LEVELS.index(level) + 1]
    # Let the game resolve its own flag/axe animation. An enemy ID alone is ambiguous.
    frame = env.step_raw_render if render else env.step_raw
    for frames in range(1, 1601):
        frame(0)
        if env.is_dead or env.is_dying:
            break
        if expected is None and (env.world, env.stage) == level and ram[0x770] == 2 and ram[0x772] == 4:
            return True, "victory sequence complete", frames
        if (env.world, env.stage) == expected:
            return True, f"advanced to {env.world}-{env.stage}", frames
    return False, f"unexpected end at {env.world}-{env.stage}", frames


def idle(env: Game, delay: int, render: bool = False) -> bool:
    frame = env.step_raw_render if render else env.step_raw
    for _ in range(delay):
        frame(0)
        if terminal(env):
            return False
    return True


def advance(env: Game, action: int, render: bool = False) -> bool:
    # A transient flag or death can end a decision before the fourth frame.
    step = env.step_raw_render if render else env.step_raw
    buttons = BUTTONS[action]
    for _ in range(FRAME_SKIP):
        step(buttons)
        if terminal(env):
            return True
    return False
