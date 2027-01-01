"""Fit one network from scratch, then require a clean margin on the continuous route."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mario_rl.runtime import write_json

from .plots import Probes
from .policy import Network
from .series import campaign
from .series import episodes
from .targets import Examples
from .targets import Feedback
from .targets import feedback


def tensor(data: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(data, device=device)


def imitation(examples: Examples, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return tensor(examples.states, device), tensor(examples.actions, device).long()


@torch.no_grad()
def accuracy(net: Network, inputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[int, float]:
    x, y = inputs
    logits = torch.cat([net(piece) for piece in x.split(4096)])
    target = logits.gather(1, y[:, None])
    logits.scatter_(1, y[:, None], -torch.inf)
    margin = target.flatten() - logits.max(1).values
    return int((margin <= 0).sum()), float(margin.min())


def learn(
    net: Network,
    feedback: Feedback,
    winners: Examples,
    route: Examples,
    batch: int,
    passes: int,
    device: torch.device,
    probes: Probes,
) -> list[dict]:
    x, actions = imitation(feedback, device)
    gain, risk, weight = (tensor(t, device) for t in (feedback.gain, feedback.risk, feedback.weights))
    anchors = imitation(route, device)
    broad = imitation(winners, device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, fused=device.type == "cuda")
    log = []
    for epoch in range(passes):
        total = torch.zeros(3, device=device)
        steps = 0
        for indices in torch.randperm(len(x), device=device).split(batch):
            samples = [torch.randint(len(a[1]), (batch // 8,), device=device) for a in (anchors, broad)]
            sx, sy = (torch.cat([a[j][i] for a, i in zip((anchors, broad), samples, strict=True)]) for j in range(2))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = net(sx)
                value, hit = net.feedback(x[indices], actions[indices])
                policy = F.cross_entropy(logits, sy)
                quality = ((value.float() - gain[indices]).square() * weight[indices]).mean()
                damage = (
                    F.binary_cross_entropy_with_logits(hit, risk[indices], reduction="none") * weight[indices]
                ).mean()
                loss = policy + quality + damage
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += torch.stack([policy, quality, damage]).detach()
            steps += 1
        errors, margin = accuracy(net, anchors)
        policy, quality, damage = (total / steps).tolist()
        row = dict(
            epoch=epoch + 1, steps=steps, policy=policy, quality=quality, damage=damage, errors=errors, margin=margin
        )
        log.append(row)
        print(row, flush=True)
        probes.record(net, f"Epoch {epoch + 1}")
    return log


def rehearse(net: Network, route: Examples, device: torch.device) -> list[dict]:
    # Only adjust the actor after training on all search edges. Keep the risk and value functions fixed.
    x, y = imitation(route, device)
    with torch.no_grad():
        encoded = net.encode(x)
    optim = torch.optim.AdamW(net.policy.parameters(), lr=0.004, weight_decay=0)
    log = []
    limit = 2_000
    for step in range(limit + 1):
        if step % 50 == 0:
            errors, margin = accuracy(net, (x, y))
            row = dict(step=step, errors=errors, margin=margin)
            log.append(row)
            if step % 500 == 0 or margin >= 1:
                print(row, flush=True)
            if margin >= 1:
                return log
            if step == limit:
                raise RuntimeError(f"Route margin did not converge ({errors} errors, margin {margin:.3f})")
        logits = net.policy(encoded)
        correct = logits.gather(1, y[:, None])
        others = logits.scatter(1, y[:, None], -torch.inf).max(1).values
        loss = F.relu(2 + others - correct.squeeze(1)).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch < 8 or args.passes < 1 or args.workers < 1:
        parser.error("Choose a batch of at least eight, positive passes and workers")
    args.out.mkdir(parents=True)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    data = episodes(args.folders)
    selected, controls = campaign(data)
    route = Examples.from_wins(selected)
    winners = Examples.from_wins(data)
    branches = feedback(data, args.workers)
    stats = dict(
        episodes=len(data),
        won=sum(e.won for e in data),
        route=len(route.actions),
        imitation=len(winners.actions),
        edges=len(branches.actions),
        visits=branches.visits,
        simulations=sum(e.row["simulations"] for e in data),
        seconds=time.monotonic() - start,
    )
    print(stats, flush=True)
    write_json(args.out / "data.json", stats)
    write_json(args.out / "config.json", dict(vars(args), out=str(args.out), folders=list(map(str, args.folders))))
    write_json(args.out / "selected.json", [e.row for e in selected])
    (args.out / "teacher.pads").write_bytes(controls)
    net = Network().to(device)
    probes = Probes(args.out, controls, len(selected))
    probes.record(net, "Initial")
    stats = learn(net, branches, winners, route, args.batch, args.passes, device, probes)
    write_json(args.out / "epochs.json", stats)
    torch.save(net.state_dict(), args.out / "pretrained.pt")
    log = rehearse(net, route, device)
    write_json(args.out / "rehearsal.json", log)
    torch.save(net.state_dict(), args.out / "policy.pt")
    probes.record(net, "Final")
    print(f"Finished in {time.monotonic() - start:.1f}s")


if __name__ == "__main__":
    main()
