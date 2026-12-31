"""Single-row CPU inference with the same reduction order as the compatible MKL kernel."""

from __future__ import annotations

import os
from functools import lru_cache

import mario_single_env as native
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .game import CLEAN_BONUS
from .learn import Prediction
from .policy import RIDER
from .policy import RIVAL
from .policy import Policy


def compatible_mkl() -> bool:
    return os.environ.get("MKL_CBWR") == "COMPATIBLE" and torch.backends.mkl.is_available()


def available() -> bool:
    return hasattr(native, "Matvec") and compatible_mkl()


def pack(weight: torch.Tensor) -> torch.Tensor:
    # Each lane accumulates a different output in MKL's order.
    return weight.detach().view(-1, native.Matvec.block, weight.shape[1]).transpose(1, 2).contiguous()


def layers(policy: Policy, head: Prediction) -> tuple[nn.Linear, ...]:
    return policy.ride[0], policy.ride[2], policy.road[1], policy.trunk[0], policy.trunk[2], head.value[0]


class Dense:
    def __init__(self, layer: nn.Linear, packed: torch.Tensor) -> None:
        self.dot = native.Matvec(packed.numpy(), layer.bias.detach().numpy())
        self.tensor = torch.empty(1, layer.out_features)
        self.output = self.tensor.numpy()

    def matches(self, layer: nn.Linear, rng: np.random.Generator) -> bool:
        for _ in range(3):
            x = rng.standard_normal((1, layer.in_features), dtype=np.float32)
            self.dot.run(x, self.output)
            if not torch.equal(self.tensor, layer(torch.from_numpy(x))):
                return False
        return True

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.dot.run(x, self.output)
        F.silu(self.tensor, inplace=True)
        return self.output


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
    if not available():
        return None
    linear = layers(policy, head)
    weights = packed or tuple(pack(layer.weight) for layer in linear)
    dense = tuple(Dense(layer, w) for layer, w in zip(linear, weights, strict=True))
    # BLAS versions can select different reductions for the same shape.
    rng = np.random.default_rng(42)
    if not all(d.matches(layer, rng) for d, layer in zip(dense, linear, strict=True)):
        return None
    return Single(policy, head, horizon, dense)
