"""Evaluate the greedy policy from fully rendered starts and retain its verified decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from evaluate_frozen import network
from recipe_io import digest
from recipe_io import read

from mario_rl.outcomes import Result
from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.game import FRAME_SKIP
from smb3.game import Console
from smb3.game import Signal
from smb3.game import rom_path
from smb3.metrics import scores
from smb3.observation import observe
from smb3.overworld import finish
from smb3.rewards import TimeBonus
from smb3.rewards import timer
from smb3.traces import record


@torch.inference_mode()
def measure(level: Start, model: Path, out: Path, rate: float, limit: int) -> dict:
    game = Console(render=True)
    game.planner = None
    game.load(level.state)
    net = network(model)
    clock = TimeBonus(timer(game.ram), rate)
    live = bytearray()
    previous = frames = 0
    while not game.signal() and frames < limit:
        state = observe(game, previous)
        previous = net.action(state)
        elapsed = game.hold(previous, min(limit - frames, FRAME_SKIP))
        clock.observe(game.ram)
        record(live, state, previous, elapsed)
        frames += elapsed
    death = game.signal() == Signal.DEATH
    won, extra = finish(game, level.course)
    result = Result.WIN if won else Result.DEATH if death else Result.CUTOFF
    name = level.course.name
    if won:
        (out / f"{name}.samples").write_bytes(live)
    return dict(course=name, delay=0, frames=frames, transition=len(extra), result=result.name, **clock.report(result))


def evaluate(model: Path, out: Path, workers: int, schedule: dict) -> list[dict]:
    out.mkdir(parents=True)
    run = Run(out, workers, rom_path, monitor=True)
    try:
        fingerprint = digest(model)
        levels = starts(render=True)
        with run.stage("Greedy clock evaluation"):
            before = int(run.meter[0])
            rows = run.map(measure, [(s, model, out, schedule["time_bonus"], schedule["limit"]) for s in levels])
            if (
                sum(r["frames"] + r["transition"] for r in rows) != int(run.meter[0]) - before
                or run.meter[0] != run.meter[1]
            ):
                raise RuntimeError("Greedy and rendered counters disagree")
        stats = scores(rows)
        report = dict(
            sha256=fingerprint,
            wins=stats["wins"],
            trials=len(rows),
            time_left=sum(r["time_left"] or 0 for r in rows),
            frames=sum(r["frames"] for r in rows),
            total_reward=sum(r["reward"] for r in rows),
        )
        write_json(out / "episodes.json", rows)
        write_json(out / "summary.json", report)
        print(report, flush=True)
        return rows
    finally:
        run.close()


def main() -> None:
    from recipe_io import PLANS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    evaluate(args.model, args.out, args.workers, read(PLANS / "time.json"))


if __name__ == "__main__":
    main()
