"""Allocate streams by measured hardware share, then refit only auxiliary heads."""

from __future__ import annotations

import random
import time
from pathlib import Path

from recipe_io import digest
from recipe_io import read

from mario_rl.runtime import write_json
from smb3.survey import Settings
from smb3.survey import partition


def assignment(schedule: dict, round_id: int, courses: int, setup: int) -> tuple[Settings, int, dict]:
    roles = schedule["roles"]
    if round_id == 0:
        config = schedule["initial"]
        parts = partition(config["frames"] - setup, [1] * courses, config["shares"])
        seed = config["seed"]
        frames = config["frames"]
    else:
        turn = round_id - 1
        order = list(range(courses))
        random.Random(schedule["seed"]).shuffle(order)
        hosts = [i for i, n in enumerate(schedule["streams"]) for _ in range(n)]
        rates = schedule["rates"][turn]
        scale = sum(rates[i] for i in hosts)
        frames = schedule["frames"]
        if not hosts or len(hosts) > courses or min(rates) <= 0 or frames <= setup:
            raise ValueError("Invalid collection budget")
        carry = 0
        parts = [[] for _ in roles]
        for i, slot in enumerate(hosts):
            count, carry = divmod((frames - setup) * rates[slot] + carry, scale)
            parts[slot].append((order[(turn * len(hosts) + i) % courses], count))
        seed = schedule["seed"] + turn * schedule["stride"]
    if sum(count for part in parts for _, count in part) + setup != frames:
        raise ValueError("Assignments exceed physical frame budget")
    return guided(schedule, seed, courses), frames, dict(zip(roles, parts, strict=True))


def guided(schedule: dict, seed: int, courses: int) -> Settings:
    return Settings(
        seed,
        schedule["simulations"],
        0,
        courses,
        limit=schedule["limit"],
        time_bonus=schedule.get("time_bonus", 0.0),
        standard_first=schedule.get("standard_first", False),
    )


def update(folder: Path, actor: Path, seed: int, workers: int) -> Path:
    import torch

    from smb3.learn import Feedback
    from smb3.learn import refit_feedback
    from smb3.policy import Network
    from smb3.targets import Branches
    from smb3.targets import demonstrations

    started = time.monotonic()
    parts = []
    demonstrations(folder, workers, feedback=parts)
    batch = Branches.combine(parts)
    del parts
    stats = read(folder / "results.json")
    assert int(batch.counts.sum()) == stats["visits"]
    device = torch.device("cuda")
    data = Feedback.load(batch, device)
    net = Network.load(actor).to(device)
    before = {k: v.clone() for k, v in net.state_dict().items() if k.startswith(("body.", "policy.", "estimate."))}
    loss = refit_feedback(net, data, torch.Generator(device=device).manual_seed(seed))
    same = {k: torch.equal(v, net.state_dict()[k]) for k, v in before.items()}
    assert all(v for k, v in same.items() if not k.startswith("estimate."))
    assert not all(same.values()) and all(torch.isfinite(v).all() for v in net.parameters())
    output = folder / "updated.pt"
    torch.save(net.state_dict(), output)
    seconds = time.monotonic() - started
    from smb3.learn import BATCH

    record = dict(
        seed=seed,
        loss=loss,
        seconds=seconds,
        inputs=len(batch.step),
        counts=batch.counts.tolist(),
        updates=(len(batch.step) + BATCH - 1) // BATCH,
        actor=digest(actor),
        updated=digest(output),
    )
    write_json(folder / "update.json", record)
    print(
        f"Value refresh  {record['updates']:,} updates  {seconds:.2f}s  loss {loss:.4f}  {record['updated'][:12]}",
        flush=True,
    )
    return output
