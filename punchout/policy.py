"""One shared representation for controller choices, future gain and hit risk."""

from __future__ import annotations

from pathlib import Path

import torch
from mario_single_env.punchout import features
from mario_single_env.punchout import moves
from torch import nn


class Network(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("bits", torch.tensor([1 << k for k in range(8)], dtype=torch.uint8), persistent=False)
        self.body = nn.Sequential(
            nn.Linear(features * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.policy = nn.Linear(256, len(moves))
        self.estimate = nn.Linear(256, 1)
        self.advantage = nn.Linear(256, len(moves))
        self.risk = nn.Linear(256, len(moves))

    def encode(self, states: torch.Tensor) -> torch.Tensor:
        return self.body((states.unsqueeze(-1) & self.bits).ne(0).flatten(1).float())

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.policy(self.encode(states))

    def feedback(self, states: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(states)
        q = self.advantage(h)
        value = self.estimate(h) + q - q.mean(1, keepdim=True)
        return (value.gather(1, actions[:, None]).squeeze(1), self.risk(h).gather(1, actions[:, None]).squeeze(1))

    @classmethod
    def load(cls, path: Path) -> Network:
        net = cls()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return net.eval()
