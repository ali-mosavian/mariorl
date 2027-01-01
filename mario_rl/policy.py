"""One dueling network maps current RAM and the previous button combination to eight action scores."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .game import BUTTONS

# Level and room, player state, movement, position and subpixel motion.
PLAYER = (
    0x75F,
    0x75C,
    0x74E,
    0x74F,
    0x0E,
    0x1D,
    0x45,
    0x57,
    0x9F,
    0x6D,
    0x86,
    0xB5,
    0xCE,
    0x400,
    0x416,
    0x433,
    0x754,
    0x756,
    0x6DE,
    0x772,
    0x77F,  # Interval timer separates stationary frames after the buttons have gone idle.
)
OBJECTS = tuple(base + i for base in (0x0F, 0x16, 0x6E, 0x87, 0xCF) for i in range(6))
MOTION = tuple(base + i for base in (0x1E, 0x46, 0x58, 0xA0, 0x401, 0x417, 0x434) for i in range(6))
BLOCKS = slice(0x500, 0x6A0)
INVENTORY = (0x75E, 0x75A)
CLOCK = slice(0x7F8, 0x7FB)
FEATURES = (
    8 * (len(PLAYER) + len(OBJECTS) + len(INVENTORY) + len(MOTION) + CLOCK.stop - CLOCK.start)
    + BLOCKS.stop
    - BLOCKS.start
)
ACTIONS = len(BUTTONS)
PAD = ACTIONS
ONE_HOT = np.vstack((np.eye(ACTIONS, dtype=np.float32), np.zeros(ACTIONS, dtype=np.float32)))


def previous(actions: bytes) -> int:
    return actions[-1] if actions else PAD


def histories(actions: bytes) -> np.ndarray:
    return np.frombuffer(bytes([PAD]) + actions, dtype=np.uint8)[:-1]


def opening_state(ram: np.ndarray) -> np.ndarray:
    # Far sprite animation varies with the start frame. Keep the course, vertical speed,
    # inventory and whether any active object is within one tile horizontally.
    fields = (0x75F, 0x75C, 0x9F, *INVENTORY)
    origin = ram[:, 0x6D:0x6E].astype(np.int32) * 256 + ram[:, 0x86:0x87]
    objects = ram[:, 0x6E:0x74].astype(np.int32) * 256 + ram[:, 0x87:0x8D]
    nearby = (ram[:, 0x0F:0x15] != 0) & (np.abs(objects - origin) < 16)
    state = np.zeros_like(ram)
    state[:, fields] = ram[:, fields]
    state[:, 0x0F] = nearby.any(axis=1)
    return state


def observe(ram: np.ndarray, past: np.ndarray) -> np.ndarray:
    first = past == PAD
    if np.any(first):
        ram = ram.copy()
        ram[first] = opening_state(ram[first])
    return np.concatenate(
        (
            np.unpackbits(ram[..., PLAYER], axis=-1) * 255,
            np.unpackbits(ram[..., OBJECTS], axis=-1) * 128,
            (ram[..., BLOCKS] != 0).astype(np.uint8) * 64,
            np.unpackbits(ram[..., INVENTORY], axis=-1) * 255,
            np.unpackbits(ram[..., MOTION], axis=-1) * 96,
            np.unpackbits(ram[..., CLOCK], axis=-1) * 255,
        ),
        axis=-1,
    )


def linear(inputs: int, outputs: int, gain: float = math.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    if not layer.weight.is_meta:
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.zeros_(layer.bias)
    return layer


class Backbone(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.fc1 = linear(FEATURES, width)
        self.ln1 = nn.LayerNorm(width)
        self.fc2 = linear(width + ACTIONS, width)
        self.ln2 = nn.LayerNorm(width)

    def forward(self, state: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.ln1(self.fc1(state.float() / 255.0)))
        return F.gelu(self.ln2(self.fc2(torch.cat((x, past), dim=1))))


class Head(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.value_stream = nn.Sequential(linear(width, 256), nn.GELU(), linear(256, 1, 1.0))
        self.advantage_stream = nn.Sequential(linear(width, 256), nn.GELU(), linear(256, ACTIONS, 0.01))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.advantage_stream(x)
        return self.value_stream(x) + (a - a.mean(dim=1, keepdim=True))


class Policy(nn.Module):
    def __init__(self, width: int = 1024) -> None:
        super().__init__()
        self.width = width
        self.backbone = Backbone(width)
        self.head = Head(width)

    def forward(self, state: torch.Tensor, past: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(state, past))

    @torch.inference_mode()
    def value(self, ram: np.ndarray, actions: bytes) -> float:
        past = np.array([previous(actions)], dtype=np.uint8)
        state = torch.from_numpy(observe(ram[None], past))
        features = self.backbone(state, torch.from_numpy(ONE_HOT[past]))
        return self.head.value_stream(features).item()

    @torch.inference_mode()
    def choose(self, ram: np.ndarray, past: np.ndarray) -> np.ndarray:
        state = torch.from_numpy(observe(ram, past))
        keys = torch.from_numpy(ONE_HOT[past])
        q = self(state, keys)
        choices = q.argmax(dim=1)
        if len(choices) > 1:
            # Close calls must agree with single-state CPU inference.
            best = q.topk(2).values
            for i in torch.where(best[:, 0] - best[:, 1] < 1e-4)[0].tolist():
                choices[i] = self(state[i : i + 1], keys[i : i + 1]).argmax()
        return choices.numpy()

    def action(self, ram: np.ndarray, actions: bytes) -> int:
        return int(self.choose(ram[None], np.array([previous(actions)], dtype=np.uint8))[0])

    def save(self, path: Path) -> None:
        torch.save({"model": self.state_dict(), "width": self.width}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> Policy:
        params = torch.load(path, map_location=device, weights_only=True)
        with torch.device("meta"):
            net = cls(params["width"])
        net.load_state_dict(params["model"], assign=True)
        return net.eval()
