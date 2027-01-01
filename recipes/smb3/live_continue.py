"""Preserve verified training wins and add the most recent policy's successful real campaign."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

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


class CampaignMiss(Exception):
    pass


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
        if not won:
            raise CampaignMiss(course.name)
        path = folder / (course.name + ".campaign.samples")
        path.write_bytes(live)
        frames = int(np.frombuffer(live, dtype=SAMPLE)["frames"].sum())
        rows.append(dict(course=course.name, kind="campaign", frames=frames, file=path.name))
        total += frames + len(extra)
    assert game.world == first + 1
    print("Campaign", len(rows), total)
    return rows


def capture(model: Path, folder: Path) -> list[dict]:
    if folder.exists():
        raise FileExistsError(folder)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        try:
            rows = preserve(model, Path(tmp), 12000)
        except CampaignMiss as miss:
            print("First-life loss on", miss, file=sys.stderr)
            raise SystemExit(3) from miss
        Path(tmp).rename(folder)
    return rows


def main() -> None:
    model, base, out = sys.argv[1:4]
    base, out = Path(base), Path(out)
    if model == "--primary":
        out.mkdir()
        new = []
        omit = "timing"
    else:
        new = capture(Path(model), out)
        omit = "campaign"
    rows = read(base / "catalog.json")
    for r in rows:
        if r["kind"] == omit:
            continue
        dst = out / r["file"]
        dst.hardlink_to(base / r["file"])
        new.append(r)
    write_json(out / "catalog.json", new)


if __name__ == "__main__":
    main()
