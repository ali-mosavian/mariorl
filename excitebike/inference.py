"""Read-only policy priors and continuation values for Excitebike searches."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache

import mario_single_env as native
import numpy as np
import torch

from .checkpoint import ActorSource
from .checkpoint import read_actor
from .game import CLEAN_BONUS
from .learn import Prediction
from .policy import Policy
from .policy import encode
from .search import HORIZON
from .vector import Single
from .vector import compatible

DEPTH = native.bike.depth


class Continuation(torch.nn.Module):
    def __init__(self, policy: Policy, prediction: Prediction, depth: int = DEPTH) -> None:
        super().__init__()
        self.policy = policy
        self.depth = depth
        self.value = prediction.value

    def forward(self, x: torch.Tensor, road: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        features = self.policy.features(x, road)
        horizon = torch.full((context.shape[0], 1), self.depth / HORIZON)
        inputs = torch.cat((features, context, horizon), dim=1)
        return self.value(inputs).flatten().clamp(-1, 1 + CLEAN_BONUS)


@dataclass(frozen=True, slots=True)
class Actor:
    policy: Policy
    prediction: Prediction
    continuation: torch.nn.Module
    opening: torch.nn.Module
    single: Single | None = None
    depth: int = DEPTH
    cache: dict[tuple[bytes, ...], float] = field(default_factory=dict, compare=False, repr=False)

    def inputs(self, ram: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, road, context = self.encode(ram)
        return torch.from_numpy(x), torch.from_numpy(road), torch.from_numpy(context)

    def encode(self, ram: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return encode(ram, course=self.policy.course is not None)

    @torch.inference_mode()
    def prior(self, ram: np.ndarray) -> tuple[int, np.ndarray]:
        pad, scores = self.opening(*self.inputs(ram)[:2])
        return 1 + int(pad.argmax()), (scores[0] / 2).softmax(0).numpy()

    def values(self, states: list[np.ndarray]) -> list[float]:
        return self.batch(states[0][None] if len(states) == 1 else np.stack(states))

    @torch.inference_mode()
    def batch(self, ram: np.ndarray) -> list[float]:
        if len(ram) != 1:
            return self.continuation(*self.inputs(ram)).tolist()
        # A batch and a single row can use different GEMM kernels. Only reuse
        # singleton predictions, with every input to the value head in the key.
        inputs = self.encode(ram)
        key = tuple(a.tobytes() for a in inputs)
        if (value := self.cache.get(key)) is None:
            if self.single:
                value = self.single(inputs[0], key[1], inputs[2])
            else:
                value = self.continuation(*map(torch.from_numpy, inputs)).item()
            if len(self.cache) >= 512:
                self.cache.clear()
            self.cache[key] = value
        return [value]


@lru_cache(maxsize=2)
def actor(source: ActorSource, depth: int = DEPTH) -> Actor:
    net, head, packed = read_actor(source)
    module = Continuation(net, head, depth).eval()
    example_ram = np.zeros((1, 2048), np.uint8)
    example = tuple(map(torch.from_numpy, encode(example_ram, course=net.course is not None)))
    with torch.inference_mode():
        graph = torch.jit.trace(module, example, check_trace=False)
        opening = torch.jit.trace(net, example[:2], check_trace=False)
        return Actor(
            net,
            head,
            torch.jit.freeze(graph, optimize_numerics=False),
            torch.jit.freeze(opening, optimize_numerics=False),
            compatible(net, head, depth / HORIZON, packed),
            depth,
        )
