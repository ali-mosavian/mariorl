"""One feed-forward imitation policy. Its inputs are a single observation of live NES RAM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from mario_single_env import bike
from mario_single_env import bike_inputs
from torch import nn

from .game import STEERING
from .game import Action

RIDER = bike.rider_features
RIVAL = bike.rival_features
WINDOW = 3
LATENT = 192


def encode(ram: np.ndarray, *, course: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return bike_inputs(np.ascontiguousarray(ram.reshape(-1, 2048)), course)


def observe(ram: np.ndarray, *, course: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    x, road, _ = encode(ram, course=course)
    return torch.from_numpy(x), torch.from_numpy(road)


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
        self.road = nn.Sequential(nn.Flatten(), nn.Linear(bike.road_cells * self.tiles.embedding_dim, 192), nn.SiLU())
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
    return from_weights(torch.load(path, weights_only=True, map_location="cpu"))


def from_weights(state: dict[str, torch.Tensor], *, assign: bool = False) -> Policy:
    net = Policy(contact="contact.0.weight" in state)
    # The first risk-trained checkpoint had a fixed coefficient.
    state.setdefault("penalty", net.penalty)
    if "course.weight" in state:
        net.enable_course()
    net.load_state_dict(state, assign=assign)
    return net.eval()
