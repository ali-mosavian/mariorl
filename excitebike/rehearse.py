"""Replay immediate crash alternatives while fitting standard starts on a frozen self-play round."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .game import rom_path
from .improve import preserve_starts
from .learn import unsafe_cost
from .policy import Policy
from .policy import load
from .policy import observe
from .starts import examples
from .targets import unsafe_actions
from .validation import validate


def positions(folder: Path) -> Iterator[tuple[np.ndarray, ...]]:
    races = folder / "races.json"
    files = (
        [row["file"] for row in json.loads(races.read_text())]
        if (folder / "verified.json").exists()
        else sorted(p.name for p in (folder / "demos").glob("*.npz"))
    )
    if not files:
        raise ValueError(f"No recorded races in {folder}")
    for name in files:
        with np.load(folder / "demos" / name) as d, np.load(folder / "branches" / name) as branches:
            trace = d["trace"]
            # The next decision can still correct a landing. Only penalize crashes before it.
            pairs = unsafe_actions(np.arange(len(trace)), trace, branches["outcomes"], horizon=1)
            if not len(pairs):
                continue
            ram = d["ram"][d["selected"]] if "selected" in d else d["ram"]
            throttle = trace["inputs"][:, :, 0, 0]
            if len(ram) != len(trace) or not (throttle == throttle[:, :1]).all():
                raise ValueError(f"Unmatched steering trials in {name}")
            ids = pairs[:, 0]
            yield ram[ids], pairs[:, 1:].astype(bool), throttle[ids, 0]


def history(source: Path, run: Path, index: int, device: str) -> tuple[torch.Tensor, ...]:
    folders = [source, source / "recovery/selfplay"]
    for i in range(1, index + 1):
        folder = run / f"round-{i:02}"
        if not (folder / "verified.json").exists():
            raise ValueError(f"Missing verified collection in {folder}")
        folders.append(folder)
    data = [item for folder in folders for item in positions(folder)]
    if not data:
        raise ValueError("No mixed crash alternatives")
    ram, bad, pad = (np.concatenate(part) for part in zip(*data, strict=True))
    x, tiles = observe(ram, course=True)
    return x.to(device), tiles.to(device), torch.from_numpy(bad).to(device), torch.from_numpy(pad).to(device)


def matched_loss(score: torch.Tensor, bad: torch.Tensor, throttle: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
    # All steering alternatives came from the same throttle. A different throttle can change the outcome.
    return (unsafe_cost(score, bad) * (throttle.argmax(1) + 1 == pad)).mean()


def batches(n: int, device: str, seed: int) -> Iterator[torch.Tensor]:
    rng = torch.Generator(device=device).manual_seed(seed)
    while True:
        yield from torch.randperm(n, device=device, generator=rng).split(1024)


def compare(job: Run, source: Path, run: Path, index: int, *, control: bool) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = run / f"round-{index:02}"
    before = folder / "before-standard.pt"
    with job.stage("Load recorded crash alternatives"):
        routes = json.loads((folder / "routes.json").read_text())
        inputs = examples(source, run, routes)
        if inputs is None:
            raise ValueError("Conflicting standard actions")
        standard = tuple(x.to(device) for x in inputs)
        x, tiles, bad, pad = history(source, run, index, device)
        seed = 900000 + index
        samples = batches(len(x), device, seed)
        digest = hashlib.sha256(before.read_bytes()).hexdigest()

    def replay(net: Policy) -> torch.Tensor:
        batch = next(samples)
        throttle, score = net(x[batch], tiles[batch])
        return matched_loss(score, bad[batch], throttle, pad[batch])

    steps = None
    for use_replay in (True, False) if control else (True,):
        out = job.out if use_replay else job.out / "control"
        out.mkdir(exist_ok=True)
        with job.stage("Rehearse with crash alternatives" if use_replay else "Matched standard-only rehearsal"):
            net = load(before).to(device).train()
            steps, accuracy = preserve_starts(net, standard, replay=replay if use_replay else None, steps=steps)
            torch.save(net.state_dict(), out / "policy.pt")
            write_json(
                out / "rehearsal.json",
                dict(
                    round=index,
                    source=digest,
                    steps=steps,
                    standard_accuracy=accuracy,
                    seed=seed,
                    mixed=len(x) if use_replay else 0,
                ),
            )
        validate(job, out / "policy.pt", out / "validation")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source", type=Path, required=True, help="Original teacher and recovery data")
    args.add_argument("--run", type=Path, required=True, help="Self-play run")
    args.add_argument("--round", type=int, required=True)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--workers", type=int, default=cores())
    args.add_argument("--control", action="store_true", help="Repeat the same updates without the crash examples")
    opts = args.parse_args()
    opts.out.mkdir(parents=True)
    job = Run(opts.out, opts.workers, rom_path)
    try:
        compare(job, opts.source, opts.run, opts.round, control=opts.control)
    finally:
        job.close()


if __name__ == "__main__":
    main()
