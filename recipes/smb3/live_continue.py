"""Preserve verified training wins and add the most recent policy's successful real campaign."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from recipe_io import read

from mario_rl.runtime import write_json
from smb3.game import FRAME_SKIP
from smb3.game import Console
from smb3.observation import observe
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.overworld import finish
from smb3.policy import actor
from smb3.traces import SAMPLE
from smb3.traces import record


def preserve(model: Path, folder: Path, limit: int) -> list[dict]:
    game = Console(render=True)
    game.planner = None
    prefix = boot(game)
    first = game.world
    network = actor(model)
    rows = []
    total = len(prefix)
    while first == game.world:
        course, travel = enter(game)
        total += len(travel)
        previous = 0
        live = bytearray()
        for _ in range(limit // FRAME_SKIP):
            if game.signal():
                break
            state = observe(game, previous)
            previous = network.action(state)
            record(live, state, previous, game.hold(previous, FRAME_SKIP))
        won, extra = finish(game, course)
        assert won, course.name
        path = folder / (course.name + ".campaign.samples")
        path.write_bytes(live)
        frames = int(np.frombuffer(live, dtype=SAMPLE)["frames"].sum())
        rows.append(dict(course=course.name, kind="campaign", frames=frames, file=path.name))
        total += frames + len(extra)
    assert game.world == first + 1
    print("Campaign", len(rows), total)
    return rows


def main() -> None:
    model, base, out = map(Path, sys.argv[1:4])
    out.mkdir()
    new = preserve(model, out, 12000)
    rows = read(base / "catalog.json")
    for r in rows:
        if r["kind"] == "campaign":
            continue
        dst = out / r["file"]
        dst.hardlink_to(base / r["file"])
        new.append(r)
    write_json(out / "catalog.json", new)


if __name__ == "__main__":
    main()
