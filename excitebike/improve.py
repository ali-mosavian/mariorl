"""Iterate on the current policy and prediction head with every new simulation."""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from .cuda_graph import CudaBackward
from .game import STEERING
from .learn import AVOIDANCE_WEIGHT
from .learn import Labeled
from .learn import Prediction
from .learn import accuracy_on
from .learn import avoidance_loss
from .learn import batches
from .learn import labeled
from .policy import Policy
from .policy import load
from .targets import Samples

BRANCH_BATCH = 4096
PASSES = 2
MIN_GRAPH_STEPS = 256
LR = 0.00024
FINAL_LR = 0.000025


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


@dataclass(frozen=True, slots=True)
class Block:
    data: Samples
    frames: int
    episodes: tuple[int, ...] = ()


def improve(
    actor: Path, folder: Path, original: Samples, data: Samples, seed: int, starts: tuple[torch.Tensor, ...]
) -> dict:
    return improve_blocks(actor, folder, original, [Block(data, 1)], 1, seed, lambda: starts)


def improve_blocks(
    actor: Path,
    folder: Path,
    original: Samples,
    blocks: Iterable[Block],
    frames: int,
    seed: int,
    starts: Callable[[], tuple[torch.Tensor, ...]],
) -> dict:
    learner = Learner(actor, original, seed, frames)
    for index, block in enumerate(blocks):
        learner.fit(block, seed + 4 * index)
    return learner.save(folder, starts())


class Learner:
    def __init__(self, actor: Path, original: Samples, seed: int, budget: int) -> None:
        self.budget = budget
        self.original = original
        device = original.x.device
        torch.manual_seed(seed)
        self.net = load(actor / "policy.pt").to(device).train()
        self.net.enable_course()
        self.head = Prediction().to(device)
        self.head.load_state_dict(torch.load(actor / "prediction.pt", weights_only=True, map_location=device))
        self.rng = torch.Generator(device=device).manual_seed(seed + 3)
        self.weights = torch.tensor([1.0] + [1.6] * (len(STEERING) - 1), device=device)
        self.optimizer = torch.optim.AdamW(
            [*self.net.parameters(), *self.head.parameters()], lr=LR, foreach=True if device.type == "cuda" else None
        )
        self.updates = self.used = self.imitated = self.done = self.rounds = 0
        self.premium = torch.zeros((), device=device, dtype=torch.long)
        self.history: list[dict] = []
        self.summaries: list[dict] = []
        self.winners: list[Labeled] = []

    def fit(self, block: Block, seed: int) -> None:
        data = block.data
        steps = math.ceil(len(data.branches) / BRANCH_BATCH) * PASSES
        rounds = max(1, round(steps * 512 / len(data.expert)))
        device = data.x.device
        # Balanced outcome loss consumes whole permutations. No rare finishes, crashes, or repeated visits get dropped.
        branch_batches = batches(len(data.branches), steps, PASSES, device, seed + 1)
        expert_batches = batches(len(data.expert), steps, rounds, device, seed + 2)
        capture = device.type == "cuda" and steps >= MIN_GRAPH_STEPS
        schedule = (
            torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, steps, eta_min=FINAL_LR)
            if block.frames == self.budget
            else None
        )
        used = imitated = 0
        accum = torch.zeros(4, device=device)
        since = 0

        def backward(branches: torch.Tensor, winners: torch.Tensor) -> None:
            replay = torch.randint(len(self.original.expert), (192,), device=device, generator=self.rng)
            policy = clone(self.net, data, winners, self.weights)
            anchor = clone(self.net, self.original, replay, self.weights)
            auxiliary = self.head.loss(self.net, data, branches)
            avoid = avoidance_loss(self.net, data, self.rng) if len(data.alternatives) else policy.new_zeros(())
            loss = policy + 0.35 * anchor + 0.35 * auxiliary + AVOIDANCE_WEIGHT * avoid
            # All captured shapes must write the same gradient buffers read by AdamW.
            self.optimizer.zero_grad(set_to_none=not capture)
            loss.backward()
            accum.add_(torch.stack((policy, anchor, auxiliary, avoid)).detach())

        train_batch = CudaBackward(backward, self.rng) if capture else backward
        for step, (branches, winners) in enumerate(zip(branch_batches, expert_batches, strict=True), 1):
            train_batch(branches, winners)
            if schedule is None:
                # The final decision count is unknown during collection. Anneal once across the live budget.
                fraction = (self.done + block.frames * (step - 1) / steps) / self.budget
                self.optimizer.param_groups[0]["lr"] = (
                    FINAL_LR + (LR - FINAL_LR) * (1 + math.cos(math.pi * fraction)) / 2
                )
            self.optimizer.step()
            if schedule is not None:
                schedule.step()
            used += len(branches)
            imitated += len(winners)
            since += 1
            if step % 1024 == 0 or step == steps:
                if not torch.isfinite(accum).all():
                    raise RuntimeError("Non-finite training loss")
                losses = (accum / since).tolist()
                self.history.append(
                    dict(
                        step=self.updates + step,
                        policy=losses[0],
                        replay=losses[1],
                        prediction=losses[2],
                        avoidance=losses[3],
                    )
                )
                print(f"update {step}/{steps}, branch inputs {used:,}, policy loss {losses[0]:.4f}", flush=True)
                accum.zero_()
                since = 0
        if used != PASSES * data.counts["decisions"] or imitated != rounds * len(data.expert):
            raise RuntimeError("Incomplete simulation or winner coverage")

        self.updates += steps
        self.done += block.frames
        self.used += used
        self.imitated += imitated
        self.rounds = rounds
        # The final accuracy check only needs labeled inputs, never the entire replay buffer.
        self.winners.extend(labeled(data, data.expert))
        self.premium += (data.expert_weights > 1).sum()
        if block.episodes:
            self.summaries.append(
                dict(
                    episodes=block.episodes, frames=block.frames, steps=steps, winner_passes=rounds, counts=data.counts
                )
            )
            print(f"Trained on {self.done:,}/{self.budget:,} live frames, {self.updates:,} updates", flush=True)

    def save(self, folder: Path, starts: tuple[torch.Tensor, ...]) -> dict:
        if not self.winners or self.done != self.budget:
            raise RuntimeError("Incomplete training stream")
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "before-standard.pt")
        extra, standard = preserve_starts(self.net, starts)
        torch.save(self.net.state_dict(), folder / "policy.pt")
        torch.save(self.head.state_dict(), folder / "prediction.pt")
        coverage = dict(blocks=self.summaries) if self.summaries else dict(winner_passes=self.rounds)
        return dict(
            updates=self.updates + extra,
            standard_updates=extra,
            branch_inputs=self.used,
            passes=PASSES,
            winner_inputs=self.imitated,
            winner_labels=sum(len(x) for x, *_ in self.winners),
            premium_labels=int(self.premium),
            winner_accuracy=accuracy_on(self.net, iter(self.winners)),
            standard_accuracy=standard,
            losses=self.history,
            **coverage,
        )
