"""One life on the headless FCEUmm backend used by the search workers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from gym_super_mario_bros.roms import rom_path

from mario_rl.environment.controls import BUTTONS

if TYPE_CHECKING:
    from mario_single_env import MarioSingleEnv

FRAME_SKIP = 4
LEVELS = tuple((w, s) for w in range(1, 9) for s in range(1, 5))


def power_on() -> MarioSingleEnv:
    from mario_single_env import MarioSingleEnv

    return MarioSingleEnv(rom_path(False, "vanilla"))


def start(level: tuple[int, int], initial: np.ndarray | None = None) -> MarioSingleEnv:
    if level not in LEVELS:
        raise ValueError(f"Unknown level {level}")
    env = power_on()
    env.reset(*level)
    if initial is not None:
        env.load_state(initial)
    if (env.world, env.stage) != level or env.done or env.player_state != 8:
        raise RuntimeError(f"Failed to load {level}")
    return env


class StartIgnored(RuntimeError):
    def __init__(self, elapsed: int) -> None:
        self.elapsed = elapsed
        super().__init__(f"Start was ignored. The title demo ended at frame {elapsed}.")


def enter_level(env: MarioSingleEnv, level: tuple[int, int], render: bool = False, *, title_wait: int = 0) -> int:
    frame = env.step_raw_render if render else env.step_raw
    ram = env.ram_buffer()
    before = 0
    if level == LEVELS[0]:
        if title_wait < 0:
            raise ValueError("Title wait must be nonnegative")
        before = 65 + title_wait
        for _ in range(before):
            frame(0)
        frame(8)  # Start
        before += 1
    for i in range(2400):
        frame(0)
        if env.is_dead or env.is_dying:
            if level == LEVELS[0] and ram[0x770] == 0:
                raise StartIgnored(before + i + 1)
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


def position(env: MarioSingleEnv) -> int:
    # A wrong passage in a looping castle can scroll the camera left of the level origin.
    x = int(env.x_pos)
    return x - 0x10000 if x >= 0x8000 else x


def terminal(env: MarioSingleEnv) -> bool:
    # In a power-on game the binding's done property only checks for game over.
    return env.flag_get or env.is_dead or env.is_dying


def confirm_finish(env: MarioSingleEnv, level: tuple[int, int], render: bool) -> tuple[bool, str, int]:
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


def probe_finish(env: MarioSingleEnv, level: tuple[int, int]) -> tuple[bool, int]:
    # A castle can report victory two frames before death. Keep the search node at the last input.
    if not env.flag_get:
        return False, 0
    before = env.save_state()
    try:
        clear, _, frames = confirm_finish(env, level, False)
        return clear, frames
    finally:
        env.load_state(before)


def idle(env: MarioSingleEnv, delay: int, render: bool = False) -> bool:
    frame = env.step_raw_render if render else env.step_raw
    for _ in range(delay):
        frame(0)
        if terminal(env):
            return False
    return True


def advance(env: MarioSingleEnv, action: int) -> bool:
    # Bypass step()'s writes to the area timer. Check every frame for transient flags.
    buttons = BUTTONS[action]
    for _ in range(FRAME_SKIP):
        env.step_raw(buttons)
        if terminal(env):
            return True
    return False
