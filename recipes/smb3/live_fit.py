"""Adapt one policy to additional verified trajectories while preserving prior winning actions."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from margin import deficits

from mario_rl.runtime import write_json
from smb3.learn import actions
from smb3.learn import tensor
from smb3.policy import Network
from smb3.traces import SAMPLE

DEVICE = torch.device("cuda")


def targets(folder: Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, slice]]:
    records = json.loads((folder / "catalog.json").read_bytes())
    pieces = []
    groups = {}
    start = 0
    for kind in dict.fromkeys(r["kind"] for r in records):
        for row in records:
            if row["kind"] == kind:
                sample = np.fromfile(folder / row["file"], dtype=SAMPLE)
                assert sample["frames"].sum() == row["frames"]
                pieces.append(sample)
        end = sum(map(len, pieces))
        groups[kind] = slice(start, end)
        start = end
    samples = np.concatenate(pieces)
    return tensor(samples["state"], DEVICE), actions(samples, DEVICE), groups


def parameters(net: Network) -> list[torch.Tensor]:
    return [*net.body.parameters(), *net.policy.parameters()]


@torch.no_grad()
def cutoff(net: Network, x: torch.Tensor, y: torch.Tensor, groups: dict[str, slice]) -> tuple[dict, torch.Tensor]:
    gap = deficits(net, x, y)
    return {k: [int((gap[v] >= 0).sum()), float(gap[v].max())] for k, v in groups.items()}, gap


def focus(gap: torch.Tensor, groups: dict[str, slice], count: int) -> torch.Tensor:
    return torch.cat(
        [
            v.start + gap[v].topk(min(v.stop - v.start, count if i else len(gap)), sorted=False).indices
            for i, v in enumerate(groups.values())
        ]
    )


def train(source: Path, data: Path, out: Path, steps: int, rounds: int, rate: float) -> None:
    out.mkdir()
    torch.manual_seed(130102)
    net = Network.load(source).to(DEVICE)
    x, y, groups = targets(data)
    args = dict(
        source=str(source),
        baseline=hashlib.sha256(source.read_bytes()).hexdigest(),
        data=str(data),
        steps=steps,
        rounds=rounds,
        lr=rate,
        examples={k: v.stop - v.start for k, v in groups.items()},
    )
    write_json(out / "adapt.json", args)
    print(args)
    start = time.monotonic()
    history = []
    best = None
    state = None

    def assess(index: int) -> torch.Tensor:
        nonlocal best, state
        checks, gap = cutoff(net, x, y, groups)
        counts = [v[0] for v in checks.values()]
        rank = (sum(counts), float(gap.max()))
        if best is None or rank < best:
            state = {k: v.clone() for k, v in net.state_dict().items()}
            best = rank
        history.append(dict(step=index, summary=checks, seconds=time.monotonic() - start))
        if index % 500 == 0 or (index >= steps and (index - steps) % 5 == 0) or not rank[0]:
            print(index, checks, "best", best, round(time.monotonic() - start, 1), flush=True)
        return gap

    opt = torch.optim.AdamW(parameters(net), lr=rate, fused=True, weight_decay=0)
    for i in range(steps):
        if not i % 35:
            gap = assess(i)
            selection = focus(gap, groups, 16384)
            active, labels = x[selection], y[selection]
        if i in (steps // 2, steps * 3 // 4, steps * 9 // 10):
            opt.param_groups[0]["lr"] *= 0.35
        opt.zero_grad(set_to_none=True)
        loss = torch.relu(deficits(net, active, labels) + 0.32).mean()
        loss.backward()
        opt.step()
    assess(steps)
    net.load_state_dict(state)
    for i in range(rounds):
        gap = assess(steps + i)
        if gap.max() < -0.035:
            break
        selection = focus(gap, groups, 8192)
        active, labels = x[selection], y[selection]
        search = torch.optim.LBFGS(
            parameters(net),
            lr=0.85,
            max_iter=55,
            history_size=15,
            tolerance_change=1e-14,
            tolerance_grad=1e-12,
            line_search_fn="strong_wolfe",
        )

        def update(
            search: torch.optim.LBFGS = search, active: torch.Tensor = active, labels: torch.Tensor = labels
        ) -> torch.Tensor:
            search.zero_grad(set_to_none=True)
            loss = torch.relu(deficits(net, active, labels) + 0.075).square().mean()
            loss.backward()
            return loss

        search.step(update)
    assess(steps + rounds)
    write_json(out / "training.json", history)
    torch.save(state, out / "candidate.pt")
    print("Selected", best)
    if best[0] == 0 and best[-1] < -0.0005:
        torch.save(state, out / "policy.pt")
        print("All demonstrations retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=5400)
    parser.add_argument("--rounds", type=int, default=75)
    parser.add_argument("--rate", type=float, default=0.00010)
    train(**vars(parser.parse_args()))
