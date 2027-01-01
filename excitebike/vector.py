"""Packed rider, road and value inference for an immutable checkpoint."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mario_rl.vector import Dense
from mario_rl.vector import compatible_layers

from .game import CLEAN_BONUS
from .learn import Prediction
from .policy import RIDER
from .policy import RIVAL
from .policy import Policy


def layers(policy: Policy, head: Prediction) -> tuple[nn.Linear, ...]:
    return policy.ride[0], policy.ride[2], policy.road[1], policy.trunk[0], policy.trunk[2], head.value[0]


class Single:
    def __init__(self, policy: Policy, head: Prediction, horizon: float, dense: tuple[Dense, ...]) -> None:
        self.width = policy.width
        self.tiles = policy.tiles.weight.detach().numpy()
        self.course = policy.course.weight.detach().numpy() if policy.course is not None else None
        self.rider1, self.rider2, self.road, self.trunk1, self.trunk2, self.value = dense
        self.out = head.value[2]
        self.horizon = np.full((1, 1), horizon, np.float32)
        self.encode = lru_cache(maxsize=256)(self._encode)

    def _encode(self, road: bytes) -> np.ndarray:
        index = np.frombuffer(road, dtype=np.int64)
        return self.road(self.tiles[index]).copy()

    def __call__(self, x: np.ndarray, road: bytes, context: np.ndarray) -> float:
        rider = self.rider2(self.rider1(x[:, : self.width]))
        if self.course is not None:
            rider = rider + self.course[int(x[0, RIDER + 3 * RIVAL])]
        hidden = self.trunk2(self.trunk1(np.concatenate((rider, self.encode(road)), axis=1)))
        self.value(np.concatenate((hidden, context, self.horizon), axis=1))
        value = self.out(self.value.tensor).item()
        return min(1 + CLEAN_BONUS, max(-1.0, value))


def compatible(
    policy: Policy, head: Prediction, horizon: float, packed: tuple[torch.Tensor, ...] = ()
) -> Single | None:
    dense = compatible_layers(layers(policy, head), F.silu, packed)
    return Single(policy, head, horizon, dense) if dense is not None else None
