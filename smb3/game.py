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
JUMP = RUN | A
LATERAL = (0, A, LEFT | A, LEFT | B)
BUTTONS = (RUN, JUMP, *LATERAL, UP, DOWN, RIGHT)
FRAME_SKIP = 4
ENCOUNTER = 15
WAND_STATE = 0x7BD
WAND_CAUGHT = 3
CHEST = 0x52
ORB = 0x4A
OBJECT_STATE = 0x661
OBJECT_ID = 0x671


@cache
def rom_path() -> str:
    return checked_rom("SMB3_ROM", SHA256)


def word(ram: memoryview, low: int, high: int) -> int:
    return ram[low] | ram[high] << 8


def signed(value: int) -> int:
    return value - 256 if value >= 128 else value


def position(ram: memoryview) -> tuple[int, int]:
    return word(ram, 0x90, 0x75), word(ram, 0xA2, 0x87)


def object_position(ram: memoryview, slot: int) -> tuple[int, int]:
    return word(ram, 0x91 + slot, 0x76 + slot), word(ram, 0xA3 + slot, 0x88 + slot)


def collected_orb(ram: memoryview) -> bool:
    return any(ram[OBJECT_STATE + i] and ram[OBJECT_ID + i] == ORB and ram[0x9A + i] for i in range(5))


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
        if r[0x14]:
            return Signal.EXIT
        if r[0x5F3]:
            treasure = r[0x729] == ENCOUNTER and r[0x5F3] == 2
            if treasure or r[WAND_STATE] >= WAND_CAUGHT or self.cartridge()[0x1974] & 0x80 or collected_orb(r):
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
