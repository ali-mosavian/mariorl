"""Train the shared trunk on search outcomes and fit action margins only on verified solutions."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .policy import ACTIONS
from .policy import ONE_HOT
from .policy import Policy
from .replay import Branches
from .runtime import write_json
from .targets import Targets
from .trajectories import Result


def batches(groups: list[torch.Tensor], size: int) -> Iterator[torch.Tensor]:
    count = math.ceil(sum(map(len, groups)) / size)
    parts = [torch.tensor_split(g[torch.randperm(len(g), device=g.device)], count) for g in groups]
    for part in zip(*parts, strict=True):
        yield torch.cat(part)


def search_loss(
    net: Policy, outcomes: nn.Linear, data: Branches, ids: torch.Tensor, buttons: torch.Tensor
) -> torch.Tensor:
    ix = data.ix[ids]
    features = net.backbone(data.state[ix], buttons[data.past[ix].long()])
    actions = data.actions[ix].long()
    labels = data.outcome[ids].long()
    rows = torch.arange(len(ids), device=ids.device)
    logits = outcomes(features).view(-1, ACTIONS, len(Result))[rows, actions]
    likelihood = F.cross_entropy(logits, labels, reduction="none")
    # Only the last 30 decisions of an actual terminal continuation get a Monte Carlo Q target.
    terminal = ((labels == Result.WIN) | (labels == Result.DEATH)) & data.near[ids]
    value = net.head(features)[rows, actions]
    error = F.smooth_l1_loss(value, data.target[ids], beta=0.1, reduction="none")
    weight = data.weight[ids]
    return torch.stack(((likelihood * weight).sum(), (error * terminal * weight).sum()))


def learn_search(
    net: Policy, head: nn.Linear, data: Branches, path: Path, passes: int, lr: float, targets: Targets | None = None
) -> dict:
    device = data.state.device
    buttons = torch.as_tensor(ONE_HOT, device=device)
    optimizer = torch.optim.AdamW([*net.parameters(), *head.parameters()], lr=lr, fused=device.type == "cuda")
    groups = [torch.where(data.outcome == kind)[0] for kind in Result]
    classes = [kind.name.lower() for kind in Result]
    report = dict(
        data.counts,
        loss_mass={
            k: float(data.weight[g].sum(dtype=torch.float64) / len(data.ix))
            for k, g in zip(classes, groups, strict=True)
        },
        epochs=[],
    )
    for epoch in range(passes):
        seen = torch.zeros(len(data.ix), device=device, dtype=torch.uint8)
        total = torch.zeros(2, device=device)
        steps = 0
        for ids in batches(groups, 6144):
            optimizer.zero_grad(set_to_none=True)
            losses = search_loss(net, head, data, ids, buttons)
            objective = losses.sum() / len(ids)
            if targets is not None:
                # Replay verified decisions alongside outcome learning so the policy keeps its action margins.
                i = torch.randint(len(targets.state), (1536,), device=device)
                scores = net(targets.state[i], buttons[targets.past[i].long()])
                objective = action_loss(scores, targets.actions[i], targets.value[i]) + 0.05 * objective
            objective.backward()
            optimizer.step()
            seen[ids] += 1
            total += losses.detach()
            steps += 1
        if not (seen == 1).all().item():
            raise RuntimeError("Search examples skipped or repeated")
        ce, q = (total / len(data.ix)).tolist()
        samples = {k: int(seen[g].sum()) for k, g in zip(classes, groups, strict=True)}
        report["epochs"].append(dict(number=epoch + 1, updates=steps, sampled=samples, outcome_loss=ce, value_loss=q))
        write_json(path, report)
        print(f"Search pass {epoch + 1} {len(data.ix):,} examples, CE {ce:.4f}, Q {q:.4f}", flush=True)
    return report


def action_loss(scores: torch.Tensor, action: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    chosen = scores.gather(1, action[:, None])
    gap = (scores + 0.25).scatter(1, action[:, None], chosen).amax(dim=1) - chosen[:, 0]
    return F.smooth_l1_loss(chosen[:, 0], target, beta=0.1) + 4 * gap.square().mean()


@torch.no_grad()
def training_quality(net: Policy, data: Targets, buttons: torch.Tensor) -> tuple[int, float]:
    scores = torch.cat(
        [
            net(state, buttons[past.long()])
            for state, past in zip(data.state.split(2048), data.past.split(2048), strict=True)
        ]
    )
    chosen = scores.gather(1, data.actions[:, None])[:, 0]
    gap = chosen - scores.scatter(1, data.actions[:, None], -torch.inf).amax(dim=1)
    if not torch.isfinite(gap).all():
        raise RuntimeError("Non-finite action scores")
    return int((gap <= 0).sum()), float(gap.min())


def imitate(net: Policy, data: Targets, epochs: int, lr: float) -> Iterator[dict]:
    device = data.state.device
    buttons = torch.as_tensor(ONE_HOT, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=device.type == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=1e-5)
    size = len(data.state)
    for epoch in range(1, epochs + 1):
        for i in torch.randperm(size, device=device).split(1536):
            opt.zero_grad(set_to_none=True)
            q = net(data.state[i], buttons[data.past[i].long()])
            action_loss(q, data.actions[i], data.value[i]).backward()
            opt.step()
        schedule.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            misses, gap = training_quality(net, data, buttons)
            print(f"Epoch {epoch} errors {misses}/{size}, minimum gap {gap:.4f}", flush=True)
            stop = gap >= 0.02 or epoch == epochs
            yield dict(epoch=epoch, errors=misses, margin=gap, stop=stop)
            if stop:
                return
