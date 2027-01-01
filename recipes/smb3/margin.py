"""Refine the decision margins on the worst verified observations without changing the model layout."""

import time
from pathlib import Path

import torch

from mario_rl.runtime import write_json
from smb3.learn import Imitation
from smb3.policy import Network
from smb3.targets import Experts


def deficits(net: Network, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pred = net.policy(net.encode(x))
    true = pred.gather(1, y[:, None])
    other = pred.scatter(1, y[:, None], -torch.inf).amax(1)
    return other - true.flatten()


def sharpen(net: Network, demo: Imitation, experts: Experts, out: Path, rounds: int = 35) -> None:
    torch.set_float32_matmul_precision("highest")
    x, y = demo.x[: experts.rehearsal], demo.y[: experts.rehearsal]
    n = experts.campaign
    best = None
    checks = []
    start = time.monotonic()
    for i in range(rounds + 1):
        with torch.no_grad():
            gap = deficits(net, x, y)
            rank = (
                int((gap[:n] >= 0).sum()),
                float(gap[:n].max().clamp(min=-0.08)),
                int((gap >= 0).sum()),
                float(gap.max()),
            )
            if best is None or rank < best:
                best = rank
                snap = {k: t.clone() for k, t in net.state_dict().items()}
            print("Margin", i, rank, "best", best, round(time.monotonic() - start, 1), flush=True)
            checks.append(dict(round=i, rank=rank))
            if i >= rounds or rank[3] < -0.08:
                break
            k = 4096
            idx = torch.cat((gap[:n].topk(min(k, n)).indices, n + gap[n:].topk(min(k, len(y) - n)).indices))
            hx, hy = x[idx], y[idx]
            weights = torch.where(idx < n, 8.0, 1.0)
        opt = torch.optim.LBFGS(
            [*net.body.parameters(), *net.policy.parameters()],
            lr=0.8,
            max_iter=70,
            tolerance_change=1e-12,
            tolerance_grad=1e-10,
            history_size=15,
            line_search_fn="strong_wolfe",
        )

        def step(
            opt: torch.optim.LBFGS = opt, weights: torch.Tensor = weights, hx: torch.Tensor = hx, hy: torch.Tensor = hy
        ) -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            loss = (weights * torch.relu(deficits(net, hx, hy) + 0.15).square()).mean()
            loss.backward()
            return loss

        opt.step(step)
    net.load_state_dict(snap)
    torch.set_float32_matmul_precision("high")
    write_json(out / "margin.json", checks)
