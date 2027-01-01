"""Train on all accepted route labels with a full-batch warmup and a gradually shrinking active set."""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from margin import deficits

from mario_rl.runtime import write_json
from smb3.learn import Imitation
from smb3.policy import Network
from smb3.targets import Experts


def rehearse(net: Network, demo: Imitation, experts: Experts, updates: int, folder: Path) -> None:
    x, y = demo.x[: experts.rehearsal], demo.y[: experts.rehearsal]
    n = experts.campaign
    optimizer = torch.optim.AdamW(
        [*net.body.parameters(), *net.policy.parameters()], lr=0.00015, fused=True, weight_decay=0
    )
    started = time.monotonic()
    log = []
    best = None
    for i in range(updates + 1):
        if i % 50 == 0 or i == updates:
            with torch.no_grad():
                gap = deficits(net, x, y)
                counts = (int((gap[:n] >= 0).sum()), int((gap >= 0).sum()))
                rank = (counts[0] * 15 + counts[1], float(torch.relu(gap + 0.12).sum()))
                if best is None or rank < best:
                    best = rank
                    chosen = i
                    snapshot = {k: t.clone() for k, t in net.state_dict().items()}
                log.append(dict(step=i, counts=counts, rank=rank))
                if i % 500 == 0 or i == updates:
                    print("Tune", i, counts, "best", best, round(time.monotonic() - started, 1), flush=True)
                if i == updates or rank[0] == 0:
                    break
                idx = gap.topk(min(len(y), max(65536, int((gap >= -9).sum()) + 32768)), sorted=False).indices
                active, labels = x[idx], y[idx]
                weights = torch.where(idx < n, 4.0, 1.0)
                t = max(0, (i / updates - 0.35) / 0.65)
                optimizer.param_groups[0]["lr"] = 0.000001 + 0.00010 * (0.5 + 0.5 * math.cos(math.pi * t))
        optimizer.zero_grad(set_to_none=True)
        scores = net.policy(net.encode(active))
        loss = (torch.nn.functional.cross_entropy(scores, labels, reduction="none") * weights).mean()
        loss.backward()
        optimizer.step()
    net.load_state_dict(snapshot)
    write_json(
        folder / "rehearsal.json", dict(history=log, chosen=chosen, rank=best, seconds=time.monotonic() - started)
    )
