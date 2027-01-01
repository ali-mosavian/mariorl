"""Controller input, frame boundaries and SMB3's two RAM banks."""

from __future__ import annotations

from functools import cache

import numpy as np
from mario_single_env import MarioSingleEnv
from mario_single_env import smb3 as native
from mario_single_env.smb3 import Signal as Signal

from mario_rl.rom import checked_rom

SHA256 = "6ea0777ca520ba7ad7b0ea0f6452140d59aa0b1dffe5045cb1e8020dde10c267"
A, B, SELECT, START, UP, DOWN, LEFT, RIGHT = (1 << bit for bit in range(8))
RUN = RIGHT | B
JUMP = RUN | A
LATERAL = (0, A, LEFT | A, LEFT | B)
BUTTONS = (RUN, JUMP, *LATERAL, UP, DOWN, RIGHT)
FRAME_SKIP = native.frame_skip
ENCOUNTER = native.encounter


@cache
def rom_path() -> str:
    return checked_rom("SMB3_ROM", SHA256)


def word(ram: memoryview, low: int, high: int) -> int:
    return ram[low] | ram[high] << 8


def position(ram: memoryview) -> tuple[int, int]:
    return native.position(ram)


class Console:
    def __init__(self, *, render: bool = False, capture: bool = False) -> None:
        self.env = MarioSingleEnv(rom_path())
        self.env.capture_rgb = capture
        self.planner = native.Planner(self.env)
        self.ram = memoryview(self.env.ram_buffer())
        self.render = render
        self.step = self.env.step_raw_render if render else self.env.step_raw
        self.save = self.env.save_state
        self.restore = self.env.load_state
        self.cartridge = self.env.cartridge_ram

    @property
    def world(self) -> int:
        return self.ram[0x727] + 1

    def replay(self, buttons: bytes) -> None:
        for pad in buttons:
            self.step(pad)

    def signal(self) -> Signal:
        return native.signal(self.env)

    def hold(self, pad: int, frames: int) -> int:
        for elapsed in range(1, frames + 1):
            self.step(pad)
            if self.signal():
                return elapsed
        return frames

    def load(self, state: bytes) -> None:
        self.restore(np.frombuffer(state, np.uint8))
