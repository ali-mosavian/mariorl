"""Preserve verified decisions using damped least squares on the closest competing actions."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from live_fit import cutoff
from live_fit import parameters
from live_fit import targets
from margin import deficits
from torch import nn

from mario_rl.runtime import write_json
from smb3.policy import Network
from smb3.policy import normalize


def tangent(
    net: Network, x: torch.Tensor, y: torch.Tensor, competitor: torch.Tensor, desired: torch.Tensor, ridge: float
) -> list[torch.Tensor]:
    pairs = []
    h = normalize(x)
    for layer in [*net.body, net.policy]:
        a = h
        h = layer(a)
        if isinstance(layer, nn.Linear):
            pairs.append((a, h))
    truth = h.gather(1, y[:, None])
    gaps = h.gather(1, competitor[:, None]).flatten() - truth.flatten()
    directions = torch.autograd.grad(gaps.sum(), [output for _, output in pairs])
    # Each affine weight gradient is an outer product. Contract the two factors separately.
    factors = [(inp.detach().double(), deriv.double()) for (inp, _), deriv in zip(pairs, directions, strict=True)]
    gram = sum((inp @ inp.T + 1) * (deriv @ deriv.T) for inp, deriv in factors)
    gram.diagonal().mul_(1 + ridge)
    alpha = torch.linalg.solve(gram, desired.double())
    update = []
    for inp, deriv in factors:
        delta = deriv * alpha[:, None]
        update.extend([(delta.T @ inp).float(), delta.sum(0).float()])
    return update


@torch.no_grad()
def apply(net: Network, base: list[torch.Tensor], change: list[torch.Tensor], rate: float) -> None:
    for dest, start, step in zip(parameters(net), base, change, strict=True):
        dest.copy_(start).add_(step, alpha=rate)


def train(model: Path, data: Path, out: Path, size: int, margin: float, steps: int) -> None:
    start = time.monotonic()
    out.mkdir()
    x, y, groups = targets(data)
    net = Network.load(model).to("cuda")
    ridge = 1e-8
    history = []
    best = None
    state = None
    for i in range(steps + 1):
        checks, gap = cutoff(net, x, y, groups)

        def loss(tensor: torch.Tensor) -> float:
            return float((tensor + margin).relu().square().sum())

        before = loss(gap)
        rank = (int((gap >= 0).sum()), float(gap.max()))
        if best is None or rank < best:
            state = {k: v.clone() for k, v in net.state_dict().items()}
            best = rank
        if not i % 10 or rank[0] == 0 or i == steps:
            print("Margin", i, checks, "best", best, round(time.monotonic() - start, 2))
        history.append(dict(step=i, counts=checks, loss=before, ridge=ridge, elapsed=time.monotonic() - start))
        if i == steps or rank[1] < -0.8 * margin:
            break
        with torch.no_grad():
            # A move can trail multiple alternatives. Constraining only the current leader lets the others take over.
            pool = gap.topk(min(len(gap), size)).indices
            logits = net.policy(net.encode(x[pool]))
            diffs = (logits - logits.gather(1, y[pool, None])).scatter(1, y[pool, None], -torch.inf)
            aims, pair = diffs.flatten().topk(len(pool))
            chosen = pool[pair // logits.shape[1]]
            rival = pair % logits.shape[1]
        baseline = [p.detach().clone() for p in parameters(net)]
        update = tangent(net, x[chosen], y[chosen], rival, -torch.relu(aims + margin), ridge)
        with torch.no_grad():
            outcome = before
            rate = 0.0
            for scale in [1.0, 0.5, 0.2, 0.05, 0.01]:
                apply(net, baseline, update, scale)
                error = loss(deficits(net, x, y))
                if error < outcome:
                    outcome = error
                    rate = scale
                    if error < 0.25 * before:
                        break
            apply(net, baseline, update, rate)
        ridge = max(1e-11, ridge * 0.5) if rate else ridge * 10
        if ridge > 1e-1:
            break
    write_json(out / "margin.json", history)
    torch.save(state, out / "candidate.pt")
    if best[0] == 0 and best[-1] < -0.0005:
        torch.save(state, out / "policy.pt")
    print("Selected", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--margin", type=float, default=0.018)
    parser.add_argument("--steps", type=int, default=120)
    train(**vars(parser.parse_args()))
