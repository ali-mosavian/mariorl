"""One shared representation with policy, position value and action-conditioned outcome heads."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mario_rl.outcomes import Result

from .game import BUTTONS
from .observation import INPUTS


class Network(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(INPUTS, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.policy = nn.Linear(256, len(BUTTONS))
        self.estimate = nn.Linear(256, 1)
        self.outcome = nn.Linear(256, len(BUTTONS) * len(Result))

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.body(inputs.float() / 128 - 1)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.encode(inputs)
        return (
            self.policy(features),
            self.estimate(features).squeeze(-1).tanh(),
            self.outcome(features).view(-1, len(BUTTONS), len(Result)),
        )

    @classmethod
    def load(cls, path: Path) -> Network:
        net = cls()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return net.eval()


class Actor:
    def __init__(self, path: Path) -> None:
        self.net = Network.load(path)
        self.input = np.empty(INPUTS, np.uint8)
        self.tensor = torch.from_numpy(self.input)

    def features(self, state: bytes) -> torch.Tensor:
        self.input[:] = np.frombuffer(state, np.uint8)
        return self.net.encode(self.tensor)

    @torch.inference_mode()
    def action(self, state: bytes) -> int:
        return BUTTONS[int(self.net.policy(self.features(state)).argmax())]

    @torch.inference_mode()
    def value(self, state: bytes) -> float:
        return float(self.net.estimate(self.features(state)).tanh().item())


@lru_cache(maxsize=1)
def actor(path: Path) -> Actor:
    # Each round publishes a new immutable path. Never cache a rolling "latest" alias.
    return Actor(path)
