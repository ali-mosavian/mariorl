"""One shared representation with policy, position value and action-conditioned outcome heads."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mario_rl.outcomes import Result
from mario_rl.vector import ReluEncoder
from mario_rl.vector import compatible_layers

from .game import BUTTONS
from .observation import INPUTS


def normalize(inputs: torch.Tensor) -> torch.Tensor:
    return inputs.float() / 128 - 1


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
        return self.body(normalize(inputs))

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


def packed_body(body: nn.Sequential, scale: np.ndarray) -> ReluEncoder | None:
    if not len(body) or len(body) % 2:
        return None
    linear = tuple(body[::2])
    if not all(isinstance(layer, nn.Linear) for layer in linear) or not all(
        isinstance(layer, nn.ReLU) for layer in body[1::2]
    ):
        return None
    layers = compatible_layers(linear, F.relu)
    return None if layers is None else ReluEncoder(layers, scale)


class Actor:
    def __init__(self, path: Path) -> None:
        self.net = Network.load(path)
        self.scale = normalize(torch.arange(256)).numpy()
        self.dense = packed_body(self.net.body, self.scale)
        # A rollout often revisits an observation. Cache only the frozen
        # network's answers, never a transition or a search statistic.
        self.action = lru_cache(maxsize=256)(self._action)
        self.value = lru_cache(maxsize=256)(self._value)

    def features(self, state: bytes) -> torch.Tensor:
        if self.dense is not None:
            return self.dense(state)
        return self.net.body(torch.from_numpy(self.scale[np.frombuffer(state, np.uint8)]))

    @torch.inference_mode()
    def _action(self, state: bytes) -> int:
        return BUTTONS[int(self.net.policy(self.features(state)).argmax())]

    @torch.inference_mode()
    def _value(self, state: bytes) -> float:
        return float(self.net.estimate(self.features(state)).tanh().item())


@lru_cache(maxsize=1)
def actor(path: Path) -> Actor:
    # Each round publishes a new immutable path. Never cache a rolling "latest" alias.
    return Actor(path)
