"""Single-row CPU inference with the same reduction order as the compatible MKL kernel."""

from __future__ import annotations

import os
from collections.abc import Callable

import mario_single_env as native
import numpy as np
import torch
from torch import nn

type Activation = Callable[..., torch.Tensor]


def compatible_mkl() -> bool:
    return os.environ.get("MKL_CBWR") == "COMPATIBLE" and torch.backends.mkl.is_available()


def available() -> bool:
    return hasattr(native, "Matvec") and compatible_mkl()


def pack(weight: torch.Tensor) -> torch.Tensor:
    # Each lane accumulates a different output in MKL's order.
    return weight.detach().view(-1, native.Matvec.block, weight.shape[1]).transpose(1, 2).contiguous()


class Dense:
    def __init__(self, layer: nn.Linear, packed: torch.Tensor, activate: Activation) -> None:
        self.activate = activate
        self.dot = native.Matvec(packed.numpy(), layer.bias.detach().numpy())
        self.tensor = torch.empty(1, layer.out_features)
        self.output = self.tensor.numpy()

    @torch.no_grad()
    def matches(self, layer: nn.Linear, rng: np.random.Generator) -> bool:
        for _ in range(3):
            x = rng.standard_normal((1, layer.in_features), dtype=np.float32)
            self.dot.run(x, self.output)
            if not torch.equal(self.tensor, layer(torch.from_numpy(x))):
                return False
        return True

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.dot.run(x, self.output)
        self.activate(self.tensor, inplace=True)
        return self.output


class ReluEncoder:
    def __init__(self, layers: tuple[Dense, ...], scale: np.ndarray) -> None:
        self.encoder = native.ReluEncoder(tuple(layer.dot for layer in layers), scale)
        # The next observation overwrites this view. Only cache head results.
        self.output = torch.from_numpy(self.encoder.output)

    def __call__(self, state: bytes) -> torch.Tensor:
        self.encoder.run(state)
        return self.output


def compatible_layers(
    linear: tuple[nn.Linear, ...], activate: Activation, packed: tuple[torch.Tensor, ...] = ()
) -> tuple[Dense, ...] | None:
    if not available() or any(layer.bias is None or layer.out_features % native.Matvec.block for layer in linear):
        return None
    weights = packed or tuple(pack(layer.weight) for layer in linear)
    dense = tuple(Dense(layer, w, activate) for layer, w in zip(linear, weights, strict=True))
    # BLAS versions can select different reductions for the same shape.
    rng = np.random.default_rng(42)
    if not all(d.matches(layer, rng) for d, layer in zip(dense, linear, strict=True)):
        return None
    return dense
