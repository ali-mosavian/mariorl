"""Alternate first-life MCTS collection and policy/value training on complete rounds."""

from __future__ import annotations

import argparse
import secrets
import shutil
from pathlib import Path

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from mario_rl.transport import connection
from mario_rl.transport import connection_args

from .cluster import Server
from .coordinator import Round
from .evaluate import evaluate
from .game import rom_path
from .history import History
from .search import SIMULATIONS
from .targets import Experts
from .teacher import starts
from .train import fit
from .train import training_args


def train_loop(run: Run, server: Server, args: argparse.Namespace) -> None:
    history = History(run.out)
    with run.stage("Starting policy"):
        levels = starts(args.source)
        experts = Experts.load(args.actor)
        actor = run.out / "initial.pt"
        shutil.copyfile(args.actor / "policy.pt", actor)
        result = evaluate(run, actor, levels, run.out / "initial", development=True)
        history.evaluate("Initial", actor, result)
    base, remainder = divmod(args.frames, args.rounds)
    for i in range(args.rounds):
        label = f"R{i + 1}"
        folder = run.out / label
        seed = args.seed + i * args.frames
        with run.stage(f"{label} self-play"):
            current = Round(
                folder,
                args.source,
                actor,
                levels,
                base + (i < remainder),
                seed,
                args.simulations,
                last=i + 1 == args.rounds,
            )
            server.collect(current, run)
            history.collect(current.status())
        actor, experts = fit(
            run,
            history,
            levels,
            folder,
            folder,
            device=args.device,
            seed=seed,
            passes=args.passes,
            rehearsal=args.rehearsal,
            label=label,
            source=actor,
            fixed=experts,
        )
        frames = sum(r["frames"] for r in history.rounds)
        collecting = sum(r["seconds"] for r in history.rounds)
        native = sum(r["native_frames"] for r in history.rounds)
        elapsed = run.elapsed
        summary = dict(
            live_frames=frames,
            native_collection_frames=native,
            collection_seconds=collecting,
            wall_seconds=elapsed,
            live_fps=frames / elapsed,
            collection_fps=frames / collecting,
            native_collection_fps=native / collecting,
            counters_complete=all(r["counters_complete"] for r in history.rounds),
            latest=str(actor.relative_to(run.out)),
            selected=str(history.best().relative_to(run.out)),
        )
        write_json(run.out / "summary.json", summary)
        print(
            f"{frames:,} live frames in {elapsed:.2f}s including updates   {summary['live_fps']:,.0f} live frames/s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    training_args(parser, 1)
    parser.add_argument("--actor", type=Path, required=True, help="Pretraining directory")
    parser.add_argument("--frames", type=int, default=10_000_000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=SIMULATIONS)
    parser.add_argument("--listen", help="Private hostname or Tailscale address, omit for local play")
    connection_args(parser)
    args = parser.parse_args()
    if not 0 < args.rounds <= args.frames or min(args.workers, args.passes, args.simulations) < 1:
        parser.error("Expected positive budgets with at least one frame per round")
    if args.listen:
        address, auth = connection(args.listen, args.port, args.key_file)
    else:
        address, auth = ("127.0.0.1", 0), secrets.token_hex(32)
    args.out.mkdir(parents=True)
    write_json(
        args.out / "config.json",
        dict(
            frames=args.frames,
            rounds=args.rounds,
            seed=args.seed,
            simulations=args.simulations,
            passes=args.passes,
            rehearsal=args.rehearsal,
            device=args.device,
            workers=args.workers,
        ),
    )
    run = Run(args.out, args.workers, rom_path)
    try:
        with Server(address, auth).online() as server:
            train_loop(run, server, args)
    finally:
        run.close()


if __name__ == "__main__":
    main()
