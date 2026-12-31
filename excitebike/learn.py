"""Behaviour cloning with optional auxiliary losses on all simulated trajectories."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .branches import Outcome
from .game import STEERING
from .policy import LATENT
from .policy import Policy
from .search import HORIZON
from .targets import Samples

AVOIDANCE_WEIGHT = 0.3


class Prediction(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.action = nn.Embedding(len(STEERING) * 2, 16)
        self.value = nn.Sequential(nn.Linear(LATENT + 7, 96), nn.SiLU(), nn.Linear(96, 1))
        self.outcome = nn.Sequential(nn.Linear(LATENT + 7 + 16, 128), nn.SiLU(), nn.Linear(128, len(Outcome)))

    def loss(self, net: Policy, data: Samples, index: torch.Tensor) -> torch.Tensor:
        obs, pad, steer, horizon, n, end = data.branches[index].long().unbind(dim=1)
        state, tiles = data.inputs(obs)
        features = net.features(state, tiles)
        x = torch.cat((features, data.context[obs], horizon[:, None] / HORIZON), dim=1)
        value = self.value(x).squeeze(1)
        a = self.action(steer + len(STEERING) * (pad - 1))
        prediction = self.outcome(torch.cat((x, a), dim=1))
        loss = F.cross_entropy(prediction, end, reduction="none") + (value - data.values[index]).square()
        raw = net.hazard(state)
        risk = raw.gather(1, steer[:, None, None].expand(-1, 1, net.windows)).squeeze(1)
        when = torch.arange(1, net.windows + 1, device=index.device)
        target = (end[:, None] == Outcome.CRASH) & (n[:, None] <= when)
        if net.contact is None:
            binary = F.binary_cross_entropy_with_logits(risk, target.float(), reduction="none")
        else:
            # Hazard is -log P(surviving). Use expm1 to keep a small crash probability precise.
            binary = torch.where(target, -torch.log((-torch.expm1(-risk)).clamp_min(1e-8)), risk)
        hazard = (binary * (horizon[:, None] >= when) * (1 + 2 * target)).mean()
        return (loss * data.weights[index]).mean() + 2.0 * hazard


def unsafe_cost(score: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    # Minimize -log P(any safe choice) without telling the policy which safe input to copy.
    safe = score.masked_fill(bad, -torch.inf)
    return torch.logsumexp(score, 1) - torch.logsumexp(safe, 1)


def avoidance_loss(net: Policy, data: Samples, rng: torch.Generator) -> torch.Tensor:
    ids = torch.randint(len(data.alternatives), (160,), device=data.x.device, generator=rng)
    pair = data.alternatives[ids]
    states = pair[:, 0]
    _, score = net(*data.inputs(states))
    return unsafe_cost(score, pair[:, 1:].bool()).mean()


def batches(size: int, updates: int, passes: int, device: torch.device, seed: int) -> Iterator[torch.Tensor]:
    rnd = torch.Generator(device=device).manual_seed(seed)
    for i in range(passes):
        steps = updates * (i + 1) // passes - updates * i // passes
        yield from torch.randperm(size, generator=rnd, device=device).tensor_split(steps)


type Labeled = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def labeled(data: Samples, examples: torch.Tensor) -> Iterator[Labeled]:
    for chunk in examples.split(8192):
        obs, pad, direction = chunk.unbind(dim=1)
        yield *data.inputs(obs), pad, direction


@torch.no_grad()
def accuracy_on(net: Policy, examples: Iterator[Labeled]) -> float:
    correct = torch.zeros((), device=net.penalty.device, dtype=torch.long)
    total = 0
    for x, tiles, pad, direction in examples:
        throttle, steer = net(x, tiles)
        correct += ((throttle.argmax(1) == pad - 1) & (steer.argmax(1) == direction)).sum()
        total += len(pad)
    return float(correct / total)


def accuracy(net: Policy, data: Samples, examples: torch.Tensor) -> float:
    return accuracy_on(net, labeled(data, examples))


def fit(
    data: Samples,
    out: Path,
    epochs: tuple[int, ...],
    passes: int,
    seed: int = 42,
    batch_size: int = 512,
    *,
    contact: bool = True,
) -> Iterator[tuple[Path, dict]]:
    device = data.x.device
    torch.manual_seed(seed)
    net = Policy(contact=contact).to(device)
    head = Prediction().to(device)
    if not passes:
        net.penalty.zero_()
    params = list(net.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs[-1], eta_min=0.00015)
    weights = torch.tensor([1.0] + [1.6] * (len(STEERING) - 1), device=device)
    out.mkdir(parents=True, exist_ok=True)
    n = len(data.expert)
    updates = ((n + batch_size - 1) // batch_size) * epochs[-1]
    aux = batches(len(data.branches), updates, passes, device, seed + 1)
    rnd = torch.Generator(device=device).manual_seed(seed + 2)
    count = 0
    steps = 0
    for epoch in range(1, epochs[-1] + 1):
        for batch in torch.randperm(n, device=device).split(batch_size):
            obs, pad, direction = data.expert[batch].unbind(dim=1)
            throttle, steer = net(*data.inputs(obs))
            loss = F.cross_entropy(throttle, pad - 1) + F.cross_entropy(steer, direction, weight=weights)
            if passes:
                idx = next(aux)
                count += len(idx)
                loss += 0.35 * head.loss(net, data, idx)
                if len(data.alternatives):
                    loss += AVOIDANCE_WEIGHT * avoidance_loss(net, data, rnd)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
        scheduler.step()
        if epoch in epochs:
            path = out / f"epoch-{epoch}.pt"
            torch.save(net.state_dict(), path)
            yield (
                path,
                dict(
                    epoch=epoch,
                    examples=n,
                    updates=steps,
                    accuracy=accuracy(net, data, data.expert),
                    branch_inputs=count,
                ),
            )
    if count != len(data.branches) * passes:
        raise RuntimeError("Not every simulated decision was trained on")
    # A shifted teacher may pick a different safe correction at the same observation.
    # Finish with the verified standard starts to keep those controls consistent.
    if len(data.standard):
        if passes:
            net.penalty.fill_(5.0 if contact else 6.0)
        obs, pad, direction = data.standard.unbind(dim=1)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.00015)
        for _ in range(128):
            throttle, steer = net(*data.inputs(obs))
            loss = F.cross_entropy(throttle, pad - 1) + F.cross_entropy(steer, direction)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
    path = out / "policy.pt"
    torch.save(net.state_dict(), path)
    if passes:
        torch.save(head.state_dict(), out / "prediction.pt")
    yield (
        path,
        dict(
            epoch=epochs[-1],
            examples=n,
            updates=steps,
            accuracy=accuracy(net, data, data.expert),
            standard_accuracy=accuracy(net, data, data.standard) if len(data.standard) else None,
            branch_inputs=count,
        ),
    )
