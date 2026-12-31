"""Continue from the recovery checkpoint. Count live race frames separately from MCTS, replay and validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from . import charts
from . import cluster
from .audit import audit
from .collect import collect
from .coordinator import Round
from .evaluate import report
from .game import rom_path
from .improve import improve
from .starts import select
from .targets import Samples
from .targets import samples
from .validation import validate


def checkpoint(run: Run, model: Path, folder: Path) -> dict:
    file = folder / "validation.json"
    if file.exists():
        metrics = json.loads(file.read_text())
        if hashlib.sha256(model.read_bytes()).hexdigest() != metrics["sha256"]:
            raise ValueError(f"Different policy in {folder}")
        return metrics
    return validate(run, model, folder)


def score(row: dict) -> tuple[int, int, float]:
    dev = row["validation"]
    reward = sum(dev[key]["reward"] for key in ("delays", "tilt_challenge", "tilt_final"))
    return 2 * dev["standard"]["pairs"] + dev["campaign_firsts"], dev["pairs"], reward


def update(run: Run, folder: Path, previous: Path, source: Path, original: Samples, seed: int) -> dict:
    file = folder / "training.json"
    if file.exists():
        return json.loads(file.read_text())
    with run.stage(f"{folder.name} branch audit and targets"):
        counts = audit(folder, run=run)
        data = samples(
            list((folder / "demos").glob("*.npz")), original.x.device.type, recovery=True, course=True, run=run
        )
        for key, field in (
            ("simulations", "rollouts"),
            ("decisions", "decisions"),
            ("outcomes", "outcomes"),
            ("firsts", "first"),
        ):
            if data.counts[key] != counts[field]:
                raise RuntimeError(f"Training {key} mismatch")
        print(counts, flush=True)
    with run.stage(f"{folder.name} policy and prediction update"):
        starts = select(source, folder, previous, original.x.device)
        result = improve(previous, folder, original, data, seed, starts)
        stats = dict(**result, **data.counts, collection=counts)
        write_json(file, stats)
        return stats


def train(
    run: Run, source: Path, actor: Path, frames: int, chunk: int, server: cluster.Server | None = None
) -> list[dict]:
    out = run.out
    if frames < 1 or chunk < 1:
        raise ValueError("Invalid training budget")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    baseline = checkpoint(run, actor / "policy.pt", out / "start")
    history = [dict(round=0, frames=0, validation=baseline)]
    with run.stage("Load original first-place demonstrations"):
        original = samples(list((source / "demos").glob("*.npz")), device, course=True, run=run)
    current = actor
    for i, done in enumerate(range(0, frames, chunk), 1):
        folder = out / f"round-{i:02}"
        budget = min(chunk, frames - done)
        if server is None or (folder / "collected.json").exists():
            collect(run, current, folder, budget, 10000 + i, rehearse=i > 1)
        else:
            server.collect(Round(current, folder, budget, 10000 + i, i > 1, last=done + budget == frames), run)
        charts.selfplay(out)
        stats = update(run, folder, current, source, original, 700000 + i)
        dev = checkpoint(run, folder / "policy.pt", folder / "validation")
        history.append(
            dict(
                round=i,
                frames=done + budget,
                validation=dev,
                selfplay=stats["collection"],
                updates=stats["updates"],
                branch_inputs=stats["branch_inputs"],
            )
        )
        write_json(out / "history.json", history)
        charts.learning(history, out / "rewards.png")
        current = folder
        torch.cuda.empty_cache()
    if sum(row["selfplay"]["frames"] for row in history[1:]) != frames:
        raise RuntimeError("Incorrect live frame total")
    return history


def confirm(run: Run, actor: Path, history: list[dict]) -> None:
    best = max(history[1:], key=score)
    final = history[-1]
    write_json(
        run.out / "selected.json",
        dict(
            best_round=best["round"],
            last_round=final["round"],
            criteria=["standard and campaign firsts", "validation pairs", "reward"],
        ),
    )
    for index in dict.fromkeys((0, best["round"], final["round"])):
        folder = run.out / f"round-{index:02}" if index else actor
        dest = run.out / "confirmation" / f"round-{index:02}"
        policy = folder / "policy.pt"
        if not (dest / "results.json").exists():
            report(run, policy, dest, confirm=True)
        evaluation = json.loads((dest / "results.json").read_text())
        if evaluation["policy_sha256"] != history[index]["validation"]["sha256"]:
            raise RuntimeError("Confirmation used a different checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Verified initial MCTS collection")
    parser.add_argument("--actor", type=Path, required=True, help="Folder with policy.pt and prediction.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--frames", type=int, default=100_000_000)
    parser.add_argument("--chunk", type=int, default=10_000_000)
    parser.add_argument("--listen", help="Allow self-play workers to join on this private IP")
    cluster.connection_args(parser)
    args = parser.parse_args()
    if args.listen:
        os.environ["MKL_CBWR"] = "COMPATIBLE"
    args.out.mkdir(parents=True, exist_ok=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        service = (
            cluster.Server(*cluster.connection(args.listen, args.port, args.key_file)).online()
            if args.listen
            else nullcontext()
        )
        with service as server:
            history = train(run, args.source, args.actor, args.frames, args.chunk, server)
        confirm(run, args.actor, history)
    finally:
        run.close()


if __name__ == "__main__":
    main()
