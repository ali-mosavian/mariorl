"""One immutable set of policy and value weights per self-play round on each host."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from mario_rl.vector import available
from mario_rl.vector import compatible_mkl
from mario_rl.vector import pack

from .learn import Prediction
from .policy import Policy
from .policy import from_weights
from .policy import load
from .vector import layers

POLICY = "policy.pt"
VALUE = "prediction.pt"
WEIGHTS = (POLICY, VALUE)


@dataclass(frozen=True, slots=True)
class MappedActor:
    path: Path


type ActorSource = Path | MappedActor


def _networks(folder: Path) -> tuple[Policy, Prediction]:
    head = Prediction()
    head.load_state_dict(torch.load(folder / VALUE, map_location="cpu", weights_only=True))
    return load(folder / POLICY), head.eval()


@contextmanager
def shared_actor(folder: Path) -> Iterator[ActorSource]:
    # On Apple Silicon the BLAS reduction can change with the alignment
    # of mapped tensors. A single rounding bit can change a search tie.
    if not compatible_mkl():
        yield folder
        return
    # The same immutable weight pages serve every worker. Scratch buffers,
    # the inference caches and the JIT graphs stay local to each process.
    with TemporaryDirectory(prefix="bike-actor-") as temp:
        path = Path(temp) / "actor.pt"
        with torch.random.fork_rng(devices=[]):
            net, head = _networks(folder)
            packed = tuple(pack(layer.weight) for layer in layers(net, head)) if available() else ()
            torch.save((net.state_dict(), head.state_dict(), packed), path)
        yield MappedActor(path)


def read_actor(source: ActorSource) -> tuple[Policy, Prediction, tuple[torch.Tensor, ...]]:
    if isinstance(source, Path):
        net, head = _networks(source)
        return net, head, ()
    policy, prediction, packed = torch.load(source.path, weights_only=True, map_location="cpu", mmap=True)
    head = Prediction()
    head.load_state_dict(prediction, assign=True)
    return from_weights(policy, assign=True), head.eval(), packed
