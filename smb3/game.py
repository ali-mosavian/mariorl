"""Controller input, frame boundaries and SMB3's two RAM banks."""

from __future__ import annotations

from enum import IntEnum
from functools import cache

import numpy as np
from mario_single_env import MarioSingleEnv

from mario_rl.rom import checked_rom

SHA256 = "6ea0777ca520ba7ad7b0ea0f6452140d59aa0b1dffe5045cb1e8020dde10c267"
A, B, SELECT, START, UP, DOWN, LEFT, RIGHT = (1 << bit for bit in range(8))
RUN = RIGHT | B
BUTTONS = (RUN, RUN | A, 0, A, LEFT | B, LEFT | B | A, UP, DOWN, RIGHT, RIGHT | A)
FRAME_SKIP = 4


@cache
def rom_path() -> str:
    return checked_rom("SMB3_ROM", SHA256)


def word(ram: memoryview, low: int, high: int) -> int:
    return ram[low] | ram[high] << 8


def signed(value: int) -> int:
    return value - 256 if value >= 128 else value


def position(ram: memoryview) -> tuple[int, int]:
    return word(ram, 0x90, 0x75), word(ram, 0xA2, 0x87)


class Signal(IntEnum):
    PLAY = 0
    DEATH = 1
    EXIT = 2


class Console:
    def __init__(self, *, render: bool = False, capture: bool = False) -> None:
        self.env = MarioSingleEnv(rom_path())
        self.env.capture_rgb = capture
        self.ram = memoryview(self.env.ram_buffer())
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
        r = self.ram
        if r[0xF1] or (r[0x14] and r[0x713]):
            return Signal.DEATH
        # A third card can go straight to the bonus sequence without the run-off timer.
        if r[0x14] or (r[0x5F3] and self.cartridge()[0x1974] & 0x80):
            return Signal.EXIT
        return Signal.PLAY

    def hold(self, pad: int, frames: int) -> int:
        for elapsed in range(1, frames + 1):
            self.step(pad)
            if self.signal():
                return elapsed
        return frames

    def load(self, state: bytes) -> None:
        self.restore(np.frombuffer(state, np.uint8))
