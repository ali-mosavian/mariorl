"""Recheck winning clears after a clock change, leaving prior training rewards and checkpoints intact."""

from __future__ import annotations

import argparse
from pathlib import Path

from recipe_io import digest
from recipe_io import read

from mario_rl.outcomes import Result
from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.collect import buttons
from smb3.episode import play_inputs
from smb3.game import Console
from smb3.game import rom_path
from smb3.overworld import finish
from smb3.rewards import TimeBonus
from smb3.rewards import timer
from smb3.targets import read_trace


def replay(folder: Path, row: dict, start: Start, rate: float) -> dict:
    game = Console(render=True)
    game.planner = None
    game.load(start.state)
    bonus = TimeBonus(timer(game.ram), rate)
    if game.hold(0, row["delay"]) != row["delay"]:
        raise RuntimeError("Archived delay could not be reproduced")
    live = read_trace(folder, row).live
    played = play_inputs(game, buttons(live), bonus=bonus)
    won, extra = finish(game, start.course)
    if not won or played != live.tobytes() or len(extra) != row["transition"]:
        raise RuntimeError(f"Different replay for {start.course.name} at seed {row['seed']}")
    return bonus.report(Result.WIN)


def rescore(root: Path, workers: int) -> None:
    progress = read(root / "progress.json")
    rate = read(root / "run.json")["schedule"]["time_bonus"]
    output = root / "rescore"
    output.mkdir()
    run = Run(output, workers, rom_path, monitor=True)
    try:
        levels = {s.course.name: s for s in starts(render=True)}
        changes = []
        for item in progress:
            folder = root / f"v{item['turn']:02}"
            path = folder / "episodes.json"
            wins = [r for r in read(path) if not r["interrupted"] and r["result"] == "WIN"]
            with run.stage(f"Replay {folder.name}"):
                results = run.map(replay, [(folder, r, levels[r["course"]], rate) for r in wins])
            updates = {}
            for row, values in zip(wins, results, strict=True):
                if any(row[k] != v for k, v in values.items()):
                    updates[str(row["index"])] = values
                    changes.append(
                        dict(
                            turn=item["turn"],
                            course=row["course"],
                            index=row["index"],
                            before=row["time_left"],
                            after=values["time_left"],
                        )
                    )
            write_json(folder / "rescore.json", dict(source=digest(path), verified=len(wins), updates=updates))
        write_json(output / "changes.json", changes)
        print(len(changes), "changed", int(run.meter[0]), "emulator frames")
    finally:
        run.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    rescore(**vars(parser.parse_args()))
