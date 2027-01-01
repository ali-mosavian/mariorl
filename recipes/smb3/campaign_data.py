"""Reconstruct genuine power-on examples and retain the accepted policy's successful training starts."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
from recipe_io import read

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.episode import play_inputs
from smb3.evaluate import greedy
from smb3.game import FRAME_SKIP
from smb3.game import Console
from smb3.game import rom_path
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.overworld import finish
from smb3.policy import actor
from smb3.scenarios import HELD_OUT
from smb3.scenarios import SHIFT
from smb3.scenarios import TRAIN_DELAYS
from smb3.traces import SAMPLE
from smb3.traces import record


def campaign(teacher: Path, folder: Path) -> list[dict]:
    tape = (teacher / "campaign.bin").read_bytes()
    demos = [row for row in read(teacher / "episodes.json") if row.get("campaign")]
    game = Console(render=True)
    game.planner = None
    prefix = boot(game)
    assert tape.startswith(prefix)
    offset = len(prefix)
    first = game.world
    summary = []
    for row in demos:
        course, travel = enter(game)
        assert not row["delay"] and row["course"] == course.name and tape[offset : offset + len(travel)] == travel
        offset += len(travel)
        span = row["frames"]
        sample = play_inputs(game, tape[offset : offset + span])
        offset += span
        won, extra = finish(game, course)
        assert won and tape[offset : offset + len(extra)] == extra
        offset += len(extra)
        out = folder / f"{course.name}.campaign.samples"
        out.write_bytes(sample)
        assert np.frombuffer(sample, dtype=SAMPLE)["frames"].sum() == span
        summary.append(dict(course=course.name, kind="campaign", frames=span, file=out.name))
    assert game.world == first + 1 and offset == len(tape)
    print("Verified power-on tape", len(summary), offset, hashlib.sha256(tape).hexdigest())
    return summary


def preserve(model: Path, start: Start, delay: int, folder: Path, limit: int) -> dict:
    game = Console(render=True)
    game.planner = None
    game.load(start.state)
    network = actor(model)
    live = bytearray()

    class Recorder:
        def action(self, state: bytes) -> int:
            pad = network.action(state)
            record(live, state, pad, FRAME_SKIP)
            return pad

    row = greedy(game, start.course, Recorder(), delay=delay, limit=limit)
    if row["result"] == "WIN":
        live[-1] = (row["frames"] - 1) % FRAME_SKIP + 1
        assert np.frombuffer(live, dtype=SAMPLE)["frames"].sum() == row["frames"]
        out = folder / f"{start.course.name}.{delay}.samples"
        out.write_bytes(live)
        return dict(**row, kind="canonical" if not delay else "timing", file=out.name)
    return row


def main() -> None:
    teacher, policy, out = map(Path, sys.argv[1:4])
    out.mkdir()
    run = Run(out, 32, rom_path, monitor=True)
    try:
        with run.stage("Power-on teacher verification"):
            demo = campaign(teacher, out)
            write_json(out / "campaign.json", demo)
        with run.stage("Preserve successful training routes"):
            levels = starts(render=True)
            assert [(s.course.name, s.digest) for s in levels] == [
                (r["name"], r["digest"]) for r in read(policy / "catalog.json")
            ]
            delays = sorted({r["delay"] for r in read(Path("timing1/catalog.json"))})
            assert not set(delays).intersection((*HELD_OUT, *SHIFT)) and set(TRAIN_DELAYS) <= set(delays)
            limit = read(policy / "config.json")["limit"]
            work = [(policy / "policy.pt", level, d, out, limit) for d in delays for level in levels]
            rows = run.map(preserve, work)
            write_json(out / "trials.json", rows)
            valid = [r for r in rows if r["result"] == "WIN"]
            write_json(out / "catalog.json", demo + valid)
            print("Kept", len(valid), len(rows), "standard", sum(not r["delay"] for r in valid))
            reference = {
                (r["course"], r["delay"]): r
                for group in ("zero", "familiar", "added")
                for r in read(Path(str(policy) + "-eval") / (group + ".json"))
            }
            diff = [
                row
                for row in rows
                if row["delay"] in TRAIN_DELAYS
                and any(row[key] != value for key, value in reference[row["course"], row["delay"]].items())
            ]
            print("Mismatches", len(diff), diff[:2])
            assert not diff
    finally:
        run.close()


if __name__ == "__main__":
    main()
