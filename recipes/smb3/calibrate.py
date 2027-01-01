"""Fit value and outcome heads on the complete validated search history with fixed policy weights."""

from __future__ import annotations

import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from recipe_io import PLANS
from recipe_io import digest
from recipe_io import read

from mario_rl.outcomes import Result
from mario_rl.runtime import write_json
from smb3.learn import Feedback
from smb3.policy import Network
from smb3.targets import Branches
from smb3.targets import read_trace

GPU = torch.device("cuda")
SEED = 92713
PARTS = 16
BATCH = 8192


def sources() -> list[Path]:
    rounds = [Path(f"R{i}-data") for i in range(1, 6)]
    plan = read(PLANS / "search.json")
    partitions = {v["source"]: k for k, v in plan["partitions"].items() if "exclude_courses" in v}
    return rounds + [Path(partitions.get(name, name)) for name in plan["feedback_order"]]


def buckets(additional: list[Path]) -> tuple[list, dict, np.ndarray]:
    rng = random.Random(SEED)
    parts = [[] for _ in range(PARTS)]
    totals = np.zeros(len(Result), np.int64)
    manifest = {}
    for path in [*sources(), *additional]:
        rows = read(path / "episodes.json")
        rng.shuffle(rows)
        rows.sort(key=lambda r: (r["counts"].get("WIN", 0), r["visits"]), reverse=True)
        indices = list(range(len(parts)))
        for i, row in enumerate(rows):
            if not i % PARTS:
                rng.shuffle(indices)
            parts[indices[i % PARTS]].append((path, row))
        counts = np.array([sum(r["counts"].get(o.name, 0) for r in rows) for o in Result])
        assert counts.sum() == sum(r["visits"] for r in rows)
        manifest[str(path)] = dict(records=len(rows), outcomes=counts.tolist())
        totals += counts
    assert (totals > 0).all()
    return parts, manifest, totals


def load_one(item: tuple) -> Branches:
    return Branches.from_archive(read_trace(*item))


def load(rows: list, total: np.ndarray) -> tuple[Feedback, np.ndarray, np.ndarray]:
    with ThreadPoolExecutor(12) as pool:
        data = Branches.combine(list(pool.map(load_one, rows)))
    # Merge already normalized each local class. Restore its fraction of the global class.
    weights = data.weight
    factor = np.count_nonzero(data.counts) * data.counts / total
    weights *= factor[data.outcome].astype(np.float32) * (PARTS * total.sum() / len(Result) / len(data.step))
    mass = np.bincount(data.outcome, weights=weights, minlength=len(Result))
    np.testing.assert_allclose(mass, PARTS * total.sum() / len(Result) * data.counts / total, rtol=2e-6)
    return Feedback.load(data, GPU), data.counts, mass


@torch.no_grad()
def diagnostic(net: Network, batch: Feedback) -> dict:
    score = torch.zeros(3, device=GPU, dtype=torch.float64)
    count = len(batch.step)
    for i in range(0, count, 32768):
        sl = slice(i, i + 32768)
        idx = batch.step[sl]
        features = net.encode(batch.x[idx])
        outcome = net.outcome(features).view(len(idx), -1, len(Result))
        y = outcome[torch.arange(len(idx), device=GPU), batch.y[idx]]
        ce = torch.nn.functional.cross_entropy(y, batch.outcome[sl], reduction="none")
        mse = (net.estimate(features).flatten().tanh() - batch.score[sl]).square()
        w = batch.weight[sl]
        score += torch.stack([w.sum(), (w * mse).sum(), (w * ce).sum()])
    weight, value, risk = score.tolist()
    return dict(value_mse=value / weight, outcome_ce=risk / weight)


def main() -> None:
    src, out = map(Path, sys.argv[1:3])
    out.mkdir()
    t0 = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    parts, manifest, total = buckets(list(map(Path, sys.argv[3:])))
    write_json(out / "sources.json", manifest)
    print("Recorded visits", total, int(total.sum()), "from", len(manifest), "datasets", flush=True)
    master = Network.load(src / "policy.pt").to(GPU)
    net = Network.load(src / "policy.pt").to(GPU)
    net.body.requires_grad_(False)
    opt = torch.optim.AdamW(
        [*net.estimate.parameters(), *net.outcome.parameters()], lr=0.002, fused=True, weight_decay=0.001
    )
    rng = torch.Generator(device=GPU).manual_seed(SEED)
    history = []
    totals = np.zeros_like(total)
    mass = np.zeros(len(Result), np.float64)
    with ThreadPoolExecutor(1) as prefetch:
        future = prefetch.submit(load, parts[0], total)
        for i in range(PARTS):
            data, counts, weights = future.result()
            if i + 1 < PARTS:
                future = prefetch.submit(load, parts[i + 1], total)
            if not i:
                with torch.no_grad():
                    x = data.x[torch.randint(len(data.x), (65536,), device=GPU)]
                    rms = net.encode(x).square().mean(dim=0).sqrt().clamp(min=1)
                    net.body[-2].weight.div_(rms[:, None])
                    net.body[-2].bias.div_(rms)
                    net.estimate.weight.zero_()
                    net.estimate.bias.zero_()
                    net.outcome.weight.zero_()
                    net.outcome.bias.zero_()
            if i == PARTS - 1:
                diagnostic_data = dict(original=diagnostic(master, data), new=diagnostic(net, data))
                write_json(out / "diagnostic.json", diagnostic_data)
                print("Before final partition", diagnostic_data, flush=True)
            if i in (PARTS // 2, PARTS - 3):
                opt.param_groups[0]["lr"] *= 0.35
            acc = torch.zeros((), device=GPU)
            batches = torch.randperm(len(data.step), device=GPU, generator=rng, dtype=torch.int32).split(BATCH)
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                loss = data.loss(net, batch)
                loss.backward()
                opt.step()
                acc += loss.detach() * len(batch)
            entry = dict(
                part=i + 1,
                rows=len(parts[i]),
                counts=counts.tolist(),
                steps=len(data.step),
                loss=float(acc) / sum(weights),
                seconds=time.monotonic() - t0,
            )
            history.append(entry)
            totals += counts
            mass += weights
            write_json(out / "progress.json", history)
            print(entry, flush=True)
            del data, batches
    np.testing.assert_array_equal(totals, total)
    np.testing.assert_allclose(mass, PARTS * total.sum() / len(Result), rtol=2e-6)
    with torch.no_grad():
        for head in (net.estimate, net.outcome):
            head.weight.div_(rms[None, :])
        net.body.load_state_dict(master.body.state_dict())
        for name, value in master.state_dict().items():
            if name.startswith(("body.", "policy.")):
                assert torch.equal(net.state_dict()[name], value)
        assert all(torch.isfinite(t).all() for t in net.parameters())
    torch.save(net.state_dict(), out / "policy.pt")
    for filename in ("config.json", "zero.json", "catalog.json", "decisions.json"):
        (out / filename).write_bytes((src / filename).read_bytes())
    if (src / "power-on.json").exists():
        (out / "power-on.json").write_bytes((src / "power-on.json").read_bytes())
    write_json(
        out / "feedback.json",
        dict(
            source=str(src),
            outcomes={r.name: int(total[r]) for r in Result},
            class_mass=mass.tolist(),
            visits=int(total.sum()),
            unchanged_policy=True,
            sha256=digest(out / "policy.pt"),
            seconds=time.monotonic() - t0,
        ),
    )


if __name__ == "__main__":
    main()
