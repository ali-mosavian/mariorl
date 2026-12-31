"""Replay every accepted episode on one machine and check the training and frame totals."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from mario_rl.outcomes import Result
from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .collect import Start
from .collect import buttons
from .episode import play_inputs
from .game import Console
from .game import Signal
from .game import rom_path
from .overworld import finish
from .teacher import starts
from .traces import Archive


def replay(folder: Path, level: Start, row: dict) -> int:
    index = row["index"]
    data = Archive.unpack((folder / "traces" / f"{index}.z").read_bytes())
    data.check(row)
    game = Console(render=True)
    game.load(level.state)
    game.replay(bytes(row["delay"]))
    if play_inputs(game, buttons(data.live)) != data.live.tobytes():
        raise ValueError(f"Different live observation or input length in episode {index}")
    death = game.signal() == Signal.DEATH
    won, extra = finish(game, level.course)
    if (
        won != (row["result"] == Result.WIN.name)
        or death != (row["result"] == Result.DEATH.name)
        or len(extra) != row["transition"]
    ):
        raise ValueError(f"Different result in episode {index}")
    steps, _ = data.paths()
    return len(steps)


def audit(run: Run, levels: dict[str, Start], folder: Path, model: Path) -> dict:
    rows = json.loads((folder / "episodes.json").read_text())
    if not rows or len(rows) != len({row["index"] for row in rows}):
        raise ValueError(f"Missing or repeated episodes in {folder}")
    count = Counter()
    for row in rows:
        count.update(row["counts"])
    outcomes = {r.name: count[r.name] for r in Result}
    frames = sum(r["frames"] for r in rows)
    decisions = sum(run.map(replay, ((folder, levels[r["course"]], r) for r in rows)))
    fitted = json.loads((model / "training.json").read_text())
    if fitted["outcomes"] != outcomes or fitted["decisions"] != decisions or fitted["visits"] != sum(outcomes.values()):
        raise ValueError("Training totals differ from the search archives")
    status = folder / "status.json"
    if status.exists():
        spent = json.loads(status.read_text())
        if spent["frames"] != frames or spent["budget"] != frames or sum(h["live"] for h in spent["hosts"]) != frames:
            raise ValueError("Live frame totals differ from the worker leases")
    return dict(
        episodes=len(rows),
        clears=sum(r["result"] == Result.WIN.name for r in rows),
        live=frames,
        branch_frames=sum(r["branch_frames"] for r in rows),
        visits=sum(outcomes.values()),
        decisions=decisions,
        outcomes=outcomes,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        levels = {s.course.name: s for s in starts(args.source)}
        config = json.loads((args.run / "config.json").read_text())
        result = {}
        with run.stage("Teacher"):
            result["teacher"] = audit(run, levels, args.source, args.actor)
        for i in range(1, config["rounds"] + 1):
            name = f"R{i}"
            folder = args.run / name
            with run.stage(name):
                result[name] = audit(run, levels, folder, folder)
            write_json(args.out / "audit.json", result)
        if sum(v["live"] for k, v in result.items() if k != "teacher") != config["frames"]:
            raise ValueError("Total live frame budget was not met")
    finally:
        run.close()


if __name__ == "__main__":
    main()
