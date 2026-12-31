"""One feed-forward imitation policy. Its inputs are a single observation of live NES RAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .game import STEERING
from .game import Action

OFFSETS = np.arange(-1, 23)
ROWS = np.array([-1, 0, 1])
RIDER = 37
RIVAL = 13
WINDOW = 3
LATENT = 192


def traffic(r: np.ndarray) -> np.ndarray:
    def bike(i: int) -> np.ndarray:
        return r[:, i : i + 4].astype(np.float32)

    def relative(v: np.ndarray) -> np.ndarray:
        return v[:, 1:] - v[:, :1]

    dx = relative(bike(0x80))
    dy = relative(bike(0x8C))
    lane = bike(0x70)
    same = (relative(lane) == 0) & (lane[:, 1:] != 0)
    dv = relative(bike(0x94) + bike(0x90) / 256)
    db = relative(bike(0xB8))
    active = (bike(0xA8)[:, 1:] > 0) & (bike(0x84)[:, 1:] % 2 == 1) & (dx > -24) & (dx < 128)
    order = np.argsort(np.where(active, np.abs(dx) + np.abs(db), 512), axis=1)
    f = np.stack(
        [
            active,
            same,
            dx / 48,
            dy / 32,
            db / 15,
            dv / 2,
            bike(0xB0)[:, 1:] / 2,
            bike(0xDC)[:, 1:].astype(np.int8),
            bike(0x98)[:, 1:] > 0,
            1 / (1 + abs(dx) / 16),
            1 / (1 + abs(dy) / 16),
            1 / (1 + abs(db) / 8),
            np.sign(dx) * dv / 2,
        ],
        axis=-1,
    ).astype(np.float32)
    f *= active[:, :, None]
    return np.take_along_axis(f, order[:, :, None], axis=1).reshape(len(r), -1)


def observe(ram: np.ndarray, *, course: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    r = ram.reshape(-1, 2048)

    def h(k: int) -> np.ndarray:
        return r[:, k].astype(np.float32)

    pitch = h(0xAC)
    air = h(0xB0) > 0
    ramp = h(0x58)
    level = (h(0xBC) + 128) % 256 - 128
    alt = h(0x3F1) - h(0x8C) - h(0xB8)
    # The game stores launch velocity and accumulated gravity in separate byte pairs.
    v = h(0x384) - h(0x37C) + (h(0x380) - h(0x378)) / 256
    speed = h(0x94) + h(0x90) / 256
    x = np.stack(
        [
            h(0x94) - 3,
            (h(0x3B6) - 23) / 6,
            air,
            (pitch - 6) / 2,
            (h(0x368) - 6) / 3,
            (h(0x368) - pitch) / 4,
            h(0x26) / 5,
            h(0x2A) / 5,
            h(0x388) / 3,
            h(0x374) / 6,
            (speed - 3) * 2,
            h(0x64) / 8,
            h(0x394) / 256,
            air * v / 3,
            (alt - level) / 24,
            alt / 36,
            level / 24,
            h(0x364),
            h(0xD4) / 4,
            h(0xC4) / 20,
            ramp / 16,
            (ramp > 0) * h(0xC8) / 64,
            h(0xCC) / 6,
            h(0x36C) / 2,
            h(0xA4) / 3,
            h(0xB8) / 32,
            (h(0x12) % 8) / 8,
            h(0xDC).astype(np.int8),
            h(0x9C) / 5,
            h(0x98) > 0,
            h(0x4C) / 4,
            h(0x6C) / 128,
            h(0xE4) / 48,
            h(0x3F2),
            h(0x46),
            (h(0x41) == 5),
            (h(0x3F) // 16) % 2,
        ],
        axis=1,
    ).astype(np.float32)
    x = np.concatenate((x, traffic(r)), axis=1)
    # The track is a 64-column ring. Read the visible stretch relative to the rider.
    lane = (r[:, 0x360, None] + ROWS).clip(0, 5)
    column = (r[:, 0xE0, None] + OFFSETS) % 64
    road = r[np.arange(len(r))[:, None, None], 0x400 + 64 * lane[:, :, None] + column[:, None, :]]
    # Three shades of flat dirt share the same physics.
    road[(road >= 0x3B) & (road <= 0x3D)] = 0x3B
    x = x.clip(-3, 3)
    if course:
        x = np.column_stack((x, r[:, 0x43]))
    return torch.from_numpy(x), torch.from_numpy(road.astype(np.int64))


class Policy(nn.Module):
    def __init__(self, *, contact: bool = True) -> None:
        super().__init__()
        self.tiles = nn.Embedding(256, 6)
        nn.init.normal_(self.tiles.weight, std=0.15)
        self.throttle = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        # The joint encoder sees the entire group and predicts two risk horizons.
        self.width = RIDER + RIVAL * (1 if contact else 3)
        self.windows = WINDOW if contact else 2
        self.ride = nn.Sequential(nn.Linear(self.width, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.road = nn.Sequential(nn.Flatten(), nn.Linear(ROWS.size * OFFSETS.size * 6, 192), nn.SiLU())
        self.trunk = nn.Sequential(nn.Linear(320, 384), nn.SiLU(), nn.Linear(384, LATENT), nn.SiLU())
        self.steer = nn.Linear(LATENT, len(STEERING))
        self.risk = nn.Sequential(
            nn.Linear(RIDER if contact else self.width, 160),
            nn.SiLU(),
            nn.Linear(160, 128),
            nn.SiLU(),
            nn.Linear(128, self.windows * len(STEERING)),
        )
        self.contact = (
            nn.Sequential(
                nn.Linear(RIDER + RIVAL, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, self.windows * len(STEERING)),
            )
            if contact
            else None
        )
        self.register_buffer("penalty", torch.tensor(3.0))
        self.course: nn.Embedding | None = None

    def enable_course(self) -> None:
        # Distinct tracks can have the same visible approach. Zero initialization preserves the starting policy.
        if self.course is None:
            self.course = nn.Embedding.from_pretrained(self.penalty.new_zeros(5, 128), freeze=False)

    def inputs(self, ram: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return observe(ram, course=self.course is not None)

    def hazard(self, x: torch.Tensor) -> torch.Tensor:
        if self.contact is None:
            return self.risk(x).view(-1, len(STEERING), self.windows)
        rider = x[:, :RIDER]
        bikes = x[:, RIDER : RIDER + 3 * RIVAL].reshape(-1, 3, RIVAL)
        pair = torch.cat((rider[:, None, :].expand(-1, 3, -1), bikes), dim=-1)
        # The negative log survival probabilities add. Inactive riders contribute exactly zero.
        contact = nn.functional.softplus(self.contact(pair))
        pressure = (contact * bikes[:, :, :1]).sum(1)
        risk = nn.functional.softplus(self.risk(rider)) + pressure
        return risk.reshape(-1, len(STEERING), self.windows)

    def features(self, x: torch.Tensor, road: torch.Tensor) -> torch.Tensor:
        rider = self.ride(x[:, : self.width])
        if self.course is not None:
            rider = rider + self.course(x[:, RIDER + 3 * RIVAL].long())
        features = torch.cat((rider, self.road(self.tiles(road))), dim=-1)
        return self.trunk(features)

    def forward(self, x: torch.Tensor, road: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        steer = self.steer(self.features(x, road))
        hazard = self.hazard(x).detach()
        if self.contact is None:
            cost = nn.functional.softplus(hazard[:, :, 0]) + 0.5 * nn.functional.softplus(hazard[:, :, 1])
        else:
            cost = hazard[:, :, 0] + 0.72 * hazard[:, :, 1] + 0.35 * hazard[:, :, 2]
        return self.throttle(x[:, :3]), steer - self.penalty * cost

    @torch.inference_mode()
    def act(self, ram: np.ndarray) -> Action:
        throttle, steer = self(*self.inputs(ram))
        return int(throttle.argmax()) + 1, int(steer.argmax())


def load(path: Path) -> Policy:
    state = torch.load(path, weights_only=True, map_location="cpu")
    net = Policy(contact="contact.0.weight" in state)
    # The first risk-trained checkpoint had a fixed coefficient.
    state.setdefault("penalty", net.penalty)
    if "course.weight" in state:
        net.enable_course()
    net.load_state_dict(state)
    return net.eval()
