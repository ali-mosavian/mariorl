"""Train a single network with complete passes through balanced search feedback."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mario_rl.outcomes import Result
from mario_rl.runtime import write_json

from .policy import Network
from .targets import ACTIONS
from .targets import Branches
from .targets import Experts

REHEARSAL = 5000
BATCH = 4096
WINNERS = 1024


def tensor(data: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(data), device=device)


def actions(steps: np.ndarray, device: torch.device) -> torch.Tensor:
    labels = ACTIONS[steps["pad"]]
    if np.any(labels < 0):
        raise ValueError("Unrecognized input")
    return tensor(labels.astype(np.int64), device)


@dataclass(slots=True)
class Imitation:
    x: torch.Tensor
    y: torch.Tensor
    campaign: int

    def batch(self, rng: torch.Generator) -> torch.Tensor:
        indices = [
            torch.randint(n, (WINNERS // 2,), generator=rng, device=self.x.device) for n in (self.campaign, len(self.y))
        ]
        return torch.cat(indices)

    @torch.no_grad()
    def errors(self, net: Network) -> tuple[int, int]:
        correct = torch.cat([net.policy(net.encode(part)).argmax(1) for part in self.x.split(BATCH)]) == self.y
        return int((~correct[: self.campaign]).sum()), int((~correct).sum())


@dataclass(slots=True)
class Feedback:
    x: torch.Tensor
    y: torch.Tensor
    step: torch.Tensor
    outcome: torch.Tensor
    score: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def load(cls, data: Branches, device: torch.device) -> Feedback:
        return cls(
            tensor(data.steps["state"], device),
            actions(data.steps, device),
            tensor(data.step, device),
            tensor(data.outcome.astype(np.int64), device),
            tensor(data.score, device),
            tensor(data.weight, device),
        )

    def loss(self, net: Network, index: torch.Tensor) -> torch.Tensor:
        steps = self.step[index]
        state = net.encode(self.x[steps])
        values = net.estimate(state).squeeze(1).tanh()
        risks = net.outcome(state).view(len(steps), -1, len(Result))
        logits = risks[torch.arange(len(steps), device=state.device), self.y[steps]]
        outcome = F.cross_entropy(logits, self.outcome[index], reduction="none")
        value = (values - self.score[index]).square()
        return ((value + outcome) * self.weight[index]).mean()

    def batches(self, rng: torch.Generator) -> tuple[torch.Tensor, ...]:
        return torch.randperm(len(self.step), device=self.x.device, generator=rng, dtype=torch.int32).split(BATCH)


def rehearse(net: Network, imitation: Imitation, experts: Experts, updates: int) -> int:
    # Optimize one complete route per start. Fitting the campaign in isolation
    # erased valid responses to the other starts, even at very low learning rates.
    x, y = imitation.x[: experts.rehearsal], imitation.y[: experts.rehearsal]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0003, fused=x.is_cuda, weight_decay=0)
    best = None
    for i in range(updates + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = net.policy(net.encode(x))
        loss = F.cross_entropy(logits, y, reduction="none")
        if i % 50 == 0 or i == updates:
            errors = logits.argmax(1) != y
            rank = (
                int(errors[: experts.campaign].sum()),
                int(errors[: experts.routes].sum()),
                int(errors.sum()),
                float(loss.detach().max()),
            )
            if best is None or rank < best:
                best = rank
                snapshot = {name: data.clone() for name, data in net.state_dict().items()}
            if i == updates or rank[-1] < 0.5:
                net.load_state_dict(snapshot)
                return i
        if i in (updates // 2, 3 * updates // 4, 9 * updates // 10):
            for group in optimizer.param_groups:
                group["lr"] *= 0.4
        loss.mean().backward()
        optimizer.step()
    raise ValueError("Expected a nonnegative rehearsal budget")


def refit_feedback(net: Network, feedback: Feedback, rng: torch.Generator) -> float:
    # Rehearsal moved the shared features. Refit the two search heads without changing any action.
    net.body.requires_grad_(False)
    heads = [*net.estimate.parameters(), *net.outcome.parameters()]
    optimizer = torch.optim.AdamW(heads, lr=0.0005, fused=feedback.x.is_cuda)
    total = torch.zeros((), device=feedback.x.device)
    batches = feedback.batches(rng)
    for index in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = feedback.loss(net, index)
        loss.backward()
        optimizer.step()
        total += loss.detach()
    net.body.requires_grad_(True)
    return float(total / len(batches))


def train(
    folder: Path,
    source: Path | None,
    data: Branches,
    experts: Experts,
    *,
    device: torch.device,
    seed: int,
    passes: int,
    rehearsal: int = REHEARSAL,
    report: Callable[[Path, dict], None] | None = None,
) -> Path:
    if passes < 0 or rehearsal < 0 or (not passes and (not rehearsal or source is None)):
        raise ValueError("Provide positive passes or a fitted checkpoint for rehearsal")
    started = time.monotonic()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    net = (Network.load(source) if source else Network()).to(device).train()
    rng = torch.Generator(device=device).manual_seed(seed)
    imitation = Imitation(tensor(experts.steps["state"], device), actions(experts.steps, device), experts.campaign)
    feedback = Feedback.load(data, device)
    lr = 0.001 if source is None else 0.00025
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, fused=device.type == "cuda")
    stages = []
    summary = dict(
        outcomes={r.name: int(data.counts[r]) for r in Result},
        visits=int(data.counts.sum()),
        decisions=len(data.step),
        unique_steps=len(data.steps),
        imitation=len(experts.steps),
        campaign=experts.campaign,
        rehearsal=experts.rehearsal,
        repair_decisions=experts.rehearsal - experts.routes,
        starts=len(experts.covered),
        passes=stages,
    )
    folder.mkdir(exist_ok=True, parents=True)

    def checkpoint(name: str, row: dict) -> Path:
        path = folder / f"{name}.pt"
        torch.save(net.state_dict(), path)
        stages.append(row)
        if report:
            report(path, row)
        write_json(folder / "training.json", dict(**summary, seconds=time.monotonic() - started))
        return path

    for epoch in range(passes):
        for group in optimizer.param_groups:
            group["lr"] = lr * (0.25 if epoch == passes - 1 and passes > 1 else 1)
        totals = torch.zeros(2, device=device)
        batches = feedback.batches(rng)
        for index in batches:
            optimizer.zero_grad(set_to_none=True)
            selected = imitation.batch(rng)
            policy = F.cross_entropy(net.policy(net.encode(imitation.x[selected])), imitation.y[selected])
            auxiliary = feedback.loss(net, index)
            (policy + 0.1 * auxiliary).backward()
            optimizer.step()
            totals += torch.stack((policy.detach(), auxiliary.detach()))
        fixed, all_errors = imitation.errors(net)
        pi, aux = (totals / len(batches)).tolist()
        row = dict(
            epoch=epoch + 1, policy=pi, auxiliary=aux, campaign_errors=fixed, errors=all_errors, updates=len(batches)
        )
        print(
            f"Pass {epoch + 1}   {len(batches)} updates   imitation errors {fixed}/{experts.campaign} campaign, "
            f"{all_errors}/{len(experts.steps)} total",
            flush=True,
        )
        path = checkpoint(f"pass-{epoch + 1}", row)
    if rehearsal:
        steps = rehearse(net, imitation, experts, rehearsal)
        auxiliary_loss = refit_feedback(net, feedback, rng)
        fixed, all_errors = imitation.errors(net)
        row = dict(epoch="rehearsal", updates=steps, auxiliary=auxiliary_loss, campaign_errors=fixed, errors=all_errors)
        print(f"Rehearsal   {steps} updates   {fixed}/{experts.campaign} campaign errors", flush=True)
        path = checkpoint("rehearsed", row)
    return path
