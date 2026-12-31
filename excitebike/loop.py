"""Continue from the recovery checkpoint. Count live race frames separately from MCTS, replay and validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from . import charts
from . import cluster
from .audit import audit
from .audit import check_targets
from .collect import collect
from .collect import prepare
from .coordinator import Round
from .evaluate import report
from .game import rom_path
from .improve import improve
from .riding import FULL_SEARCH
from .riding import Lookahead
from .starts import select
from .stream import Pipeline
from .targets import Samples
from .targets import samples
from .validation import validate
from .value_search import DEPTH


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
        check_targets(data.counts, counts)
        print(counts, flush=True)
    with run.stage(f"{folder.name} policy and prediction update"):
        starts = select(source, folder, previous, original.x.device)
        result = improve(previous, folder, original, data, seed, starts)
        stats = dict(**result, **data.counts, collection=counts)
        write_json(file, stats)
        return stats


def train(
    run: Run,
    source: Path,
    actor: Path,
    frames: int,
    chunk: int,
    server: cluster.Server | None = None,
    *,
    pipeline: int = 0,
    plan: Lookahead = FULL_SEARCH,
) -> list[dict]:
    out = run.out
    if frames < 1 or chunk < 1 or pipeline < 0:
        raise ValueError("Invalid training budget")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    history = []
    current = actor
    for i, done in enumerate(range(0, frames, chunk), 1):
        folder = out / f"round-{i:02}"
        budget = min(chunk, frames - done)
        stream = Pipeline(run, folder, budget, pipeline) if pipeline else None
        options = dict(plan=plan, pipeline=pipeline, on_episode=stream.ready.put if stream else None)
        if (folder / "collected.json").exists():
            prepare(current, folder, budget, 10000 + i, i > 1, plan, pipeline)
            work = stream.replay if stream else None
        elif server is not None:
            job = Round(current, folder, budget, 10000 + i, i > 1, last=done + budget == frames, **options)
            if stream:
                # Remote actors can collect during the initial local evaluation.
                server.run = job
            work = partial(server.collect, job, run)
        else:
            work = partial(collect, run, current, folder, budget, 10000 + i, rehearse=i > 1, **options)
        if i == 1:
            baseline = checkpoint(run, actor / "policy.pt", out / "start")
            history.append(dict(round=0, frames=0, validation=baseline))
            if stream:
                confirm_policy(run, actor, history, 0)
            with run.stage("Load original first-place demonstrations"):
                original = samples(list((source / "demos").glob("*.npz")), device, course=True, run=run)
        if stream and work and not (folder / "training.json").exists():
            stats = stream.update(work, current, source, original, 700000 + i)
        else:
            if work and not stream:
                work()
            stats = update(run, folder, current, source, original, 700000 + i)
        charts.selfplay(out)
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
        confirm_policy(run, actor, history, index)


def confirm_policy(run: Run, actor: Path, history: list[dict], index: int) -> None:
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
    parser.add_argument(
        "--pipeline-episodes", type=int, default=0, help="Train in groups of completed episodes while collecting"
    )
    parser.add_argument(
        "--search-depth", type=int, choices=(2, DEPTH), default=DEPTH, help="Decisions per MCTS rollout"
    )
    parser.add_argument("--deep-finals", nargs="+", default=(), help="Courses that use full depth in the final race")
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
            plan = Lookahead(args.search_depth, tuple(args.deep_finals))
            history = train(
                run,
                args.source,
                args.actor,
                args.frames,
                args.chunk,
                server,
                pipeline=args.pipeline_episodes,
                plan=plan,
            )
        confirm(run, args.actor, history)
    finally:
        run.close()


if __name__ == "__main__":
    main()
