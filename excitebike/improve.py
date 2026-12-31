"""Iterate on the current policy and prediction head with every new simulation."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import torch
from torch.nn import functional as F

from .cuda_graph import CudaBackward
from .game import STEERING
from .learn import AVOIDANCE_WEIGHT
from .learn import Prediction
from .learn import accuracy
from .learn import avoidance_loss
from .learn import batches
from .policy import Policy
from .policy import load
from .targets import Samples

BRANCH_BATCH = 4096
PASSES = 2
MIN_GRAPH_STEPS = 256


def clone(net: Policy, data: Samples, batch: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    obs, pad, direction = data.expert[batch].unbind(dim=1)
    throttle, steer = net(*data.inputs(obs))
    motor = F.cross_entropy(throttle, pad - 1, reduction="none")
    steering = F.cross_entropy(steer, direction, weight=weights, reduction="none")
    return ((motor + steering) * data.expert_weights[batch]).mean()


def preserve_starts(
    net: Policy,
    examples: tuple[torch.Tensor, ...],
    *,
    replay: Callable[[Policy], torch.Tensor] | None = None,
    steps: int | None = None,
) -> tuple[int, float]:
    x, tiles, actions = examples
    pad, direction = actions.unbind(dim=1)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00015)
    limit = 1024 if steps is None else steps
    for step in range(limit + 1):
        throttle, steer = net(x, tiles)
        if step == limit or (steps is None and step % 16 == 0):
            correct = (throttle.argmax(1) == pad - 1) & (steer.argmax(1) == direction)
            hits = int(correct.sum())
            if hits == len(correct) or step == limit:
                return step, hits / len(correct)
        loss = F.cross_entropy(throttle, pad - 1) + F.cross_entropy(steer, direction)
        if replay is not None:
            loss = loss + AVOIDANCE_WEIGHT * replay(net)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    raise AssertionError


def improve(
    actor: Path, folder: Path, original: Samples, data: Samples, seed: int, starts: tuple[torch.Tensor, ...]
) -> dict:
    device = data.x.device
    torch.manual_seed(seed)
    net = load(actor / "policy.pt").to(device).train()
    net.enable_course()
    head = Prediction().to(device)
    head.load_state_dict(torch.load(actor / "prediction.pt", weights_only=True, map_location=device))
    steps = math.ceil(len(data.branches) / BRANCH_BATCH) * PASSES
    # Balanced outcome loss consumes whole permutations. No rare finishes, crashes, or repeated visits get dropped.
    branch_batches = batches(len(data.branches), steps, PASSES, device, seed + 1)
    rounds = max(1, round(steps * 512 / len(data.expert)))
    expert_batches = batches(len(data.expert), steps, rounds, device, seed + 2)
    rng = torch.Generator(device=device).manual_seed(seed + 3)
    weights = torch.tensor([1.0] + [1.6] * (len(STEERING) - 1), device=device)
    capture = device.type == "cuda" and steps >= MIN_GRAPH_STEPS
    optimizer = torch.optim.AdamW(
        [*net.parameters(), *head.parameters()], lr=0.00024, foreach=True if capture else None
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.000025)
    used = imitated = 0
    history = []
    accum = torch.zeros(4, device=device)
    since = 0

    def backward(branches: torch.Tensor, winners: torch.Tensor) -> None:
        replay = torch.randint(len(original.expert), (192,), device=device, generator=rng)
        policy = clone(net, data, winners, weights)
        anchor = clone(net, original, replay, weights)
        auxiliary = head.loss(net, data, branches)
        avoid = avoidance_loss(net, data, rng) if len(data.alternatives) else policy.new_zeros(())
        loss = policy + 0.35 * anchor + 0.35 * auxiliary + AVOIDANCE_WEIGHT * avoid
        # All captured shapes must write the same gradient buffers read by AdamW.
        optimizer.zero_grad(set_to_none=not capture)
        loss.backward()
        accum.add_(torch.stack((policy, anchor, auxiliary, avoid)).detach())

    train_batch = CudaBackward(backward, rng) if capture else backward
    for step, (branches, winners) in enumerate(zip(branch_batches, expert_batches, strict=True), 1):
        train_batch(branches, winners)
        optimizer.step()
        schedule.step()
        used += len(branches)
        imitated += len(winners)
        since += 1
        if step % 1024 == 0 or step == steps:
            if not torch.isfinite(accum).all():
                raise RuntimeError("Non-finite training loss")
            losses = (accum / since).tolist()
            history.append(
                dict(step=step, policy=losses[0], replay=losses[1], prediction=losses[2], avoidance=losses[3])
            )
            print(f"update {step}/{steps}, branch inputs {used:,}, policy loss {losses[0]:.4f}", flush=True)
            accum.zero_()
            since = 0
    if used != PASSES * data.counts["decisions"] or imitated != rounds * len(data.expert):
        raise RuntimeError("Incomplete simulation or winner coverage")
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), folder / "before-standard.pt")
    extra, standard = preserve_starts(net, starts)
    torch.save(net.state_dict(), folder / "policy.pt")
    torch.save(head.state_dict(), folder / "prediction.pt")
    return dict(
        updates=steps + extra,
        standard_updates=extra,
        branch_inputs=used,
        passes=PASSES,
        winner_inputs=imitated,
        winner_passes=rounds,
        winner_labels=len(data.expert),
        premium_labels=int((data.expert_weights > 1).sum()),
        winner_accuracy=accuracy(net, data, data.expert),
        standard_accuracy=standard,
        losses=history,
    )
