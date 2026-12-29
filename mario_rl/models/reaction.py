"""Learned reaction options for a recurrent policy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from mario_rl.environment.controls import BUTTONS
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.level_policy import PLAYER

MOTION_FIELDS = PLAYER[5:16]
_MOTION = np.array(MOTION_FIELDS)


@dataclass(frozen=True, slots=True)
class Response:
    option: bytes
    launch: bytes
    offsets: np.ndarray


type Responses = dict[tuple[int, int, int], Response]
type Movement = Callable[[np.ndarray, np.ndarray, np.ndarray, int, int], bytes]


def responses(data: dict) -> Responses:
    if tuple(data["fields"]) != MOTION_FIELDS:
        raise ValueError("Unexpected motion observations")
    result = {}
    for key, choices in data["responses"].items():
        world, stage = map(int, key.split("-"))
        for button, record in choices.items():
            first = bytes(map(int, record["option"]))
            second = bytes(map(int, record.get("launch", "")))
            offsets = np.array(record["player"], dtype=np.int16)
            if (
                max(first + second, default=0) >= len(BUTTONS)
                or not 1 <= int(button) < len(BUTTONS)
                or len(first) > 14
                or len(second) > 12
                or len(offsets) > 64
                or len(offsets) != record["transient"]
                or (len(offsets) and offsets.shape != (len(offsets), len(MOTION_FIELDS)))
                or np.any((offsets < -255) | (offsets > 255))
            ):
                raise ValueError("Malformed response")
            result[world, stage, int(button)] = Response(first, second, offsets)
    return result


@dataclass(slots=True)
class Memory:
    choices: Responses
    commands: np.ndarray = field(default_factory=lambda: np.zeros((HISTORY, len(BUTTONS)), dtype=np.float32))
    sent: int = -1
    mismatches: int = 0
    repairs: int = 0
    waiting: bool = True
    anchor: np.ndarray | None = None
    active: Response | None = None
    remaining: bytes = b""
    age: int = 0
    movement: Movement | None = None
    previous: tuple[np.ndarray, np.ndarray] | None = None
    predicted: bytes = b""

    def observe(self, ram: np.ndarray, received: int) -> np.ndarray:
        if received != self.sent:
            self.mismatches += 1
            self.remaining = b""
            self.predicted = b""
            self.active = None
            if self.waiting and self.sent == 0 and self.anchor is not None:
                key = (int(ram[0x75F]) + 1, int(ram[0x75C]) + 1, received)
                self.active = self.choices.get(key)
                if self.active is not None:
                    self.remaining = self.active.option
                    self.repairs += 1
            elif not self.waiting and self.movement is not None and self.previous is not None:
                before, past = self.previous
                self.predicted = self.movement(before, ram.copy(), past, self.sent, received)
                self.repairs += int(bool(self.predicted))
        if self.movement is not None:
            # Both buffers change in place after issue(). Keep the causal pre-input observation.
            self.previous = ram.copy(), self.commands.copy()
        if self.active is None:
            if self.waiting and self.choices:
                self.anchor = ram[_MOTION]
            return ram
        # RAM aliases the live console. Correct the network input on a private copy only.
        sensed = ram.copy()
        if self.waiting:
            sensed[_MOTION] = self.anchor
        elif self.age < len(self.active.offsets):
            sensed[_MOTION] = (ram[_MOTION].astype(np.int16) - self.active.offsets[self.age]) % 256
            self.age += 1
        else:
            self.active = None
        return sensed

    def issue(self, command: int) -> int:
        if self.predicted:
            command, self.predicted = self.predicted[0], self.predicted[1:]
        # Remember the network's intention even when a short response changes the controller output.
        self.commands[:-1] = self.commands[1:]
        self.commands[-1] = 0
        self.commands[-1, command] = 1
        if self.waiting and command:
            self.waiting = False
            if self.active is not None:
                self.remaining = self.active.launch
        self.sent = command
        if self.remaining:
            self.sent = self.remaining[0]
            self.remaining = self.remaining[1:]
        return self.sent
