"""Evaluate alternate continuations from identical perturbed training states. Retain every outcome."""

from __future__ import annotations

import hashlib
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from recipe_io import read

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.game import FRAME_SKIP
from smb3.game import Console
from smb3.game import Signal
from smb3.game import rom_path
from smb3.observation import observe
from smb3.overworld import Course
from smb3.overworld import finish
from smb3.policy import Actor
from smb3.policy import actor
from smb3.scenarios import MISTAKES
from smb3.scenarios import TRAIN_MISTAKES
from smb3.scenarios import perturb
from smb3.traces import SAMPLE
from smb3.traces import record


def branch(
    game: Console, course: Course, policy: Actor, previous: int, budget: int, route: bytes
) -> tuple[str, bytes, int]:
    live = bytearray()
    for i in range(budget):
        if game.signal():
            break
        state = observe(game, previous)
        previous = route[i] if i < len(route) else policy.action(state)
        record(live, state, previous, game.hold(previous, FRAME_SKIP))
    dead = game.signal() == Signal.DEATH
    won, extra = finish(game, course)
    return ("WIN" if won else "DEATH" if dead else "CUTOFF"), bytes(live), len(extra)


def teach(start: Start, policy_file: Path, expected: dict, out: Path, limit: int) -> list[dict]:
    game = Console(render=True)
    game.load(start.state)
    network = actor(policy_file)
    n = limit // FRAME_SKIP
    reference = bytearray()
    roots = {}
    previous = 0
    for i in range(n):
        if game.signal():
            break
        if i in TRAIN_MISTAKES:
            roots[i] = game.save()
        previous = network.action(observe(game, previous))
        reference.append(previous)
        game.hold(previous, FRAME_SKIP)
    assert finish(game, start.course)[0] and hashlib.sha256(reference).hexdigest() == expected["sha256"]
    rows = []
    for step, root in roots.items():
        game.restore(root)
        wrong = perturb(reference[step])
        assert wrong != reference[step]
        spent = game.hold(wrong, FRAME_SKIP)
        position = game.save()
        for kind, suffix in (("actor", b""), ("teacher", reference[step + 1 :])):
            game.restore(position)
            outcome, data, extra = branch(game, start.course, network, wrong, n - step - 1, suffix)
            name = f"{start.course.name}.{step}.{kind}.z"
            (out / name).write_bytes(zlib.compress(data, level=1))
            rows.append(
                dict(
                    course=start.course.name,
                    mistake=step,
                    previous=reference[step],
                    forced=wrong,
                    elapsed=spent,
                    method=kind,
                    result=outcome,
                    frames=int(np.frombuffer(data, dtype=SAMPLE)["frames"].sum()),
                    transition=extra,
                    file=name,
                )
            )
    return rows


def main() -> None:
    model, source, out = map(Path, sys.argv[1:4])
    jobs, offset, count, shards = map(int, sys.argv[4:])
    assert not set(TRAIN_MISTAKES).intersection(MISTAKES)
    out.mkdir()
    run = Run(out, jobs, rom_path, monitor=True)
    try:
        limit = read(source / "config.json")["limit"]
        ref = {r["course"]: r for r in read(source / "decisions.json")}
        with run.stage("Compare recoveries on training interventions"):
            levels = starts(render=True)
            assert [(s.course.name, s.digest) for s in levels] == [
                (r["name"], r["digest"]) for r in read(source / "catalog.json")
            ]
            work = [
                (s, model, ref[s.course.name], out, limit)
                for i, s in enumerate(levels)
                if offset <= i % shards < offset + count
            ]
            batches = run.map(teach, work)
            rows = [r for b in batches for r in b]
            print(len(work), len(rows), Counter((r["method"], r["result"]) for r in rows))
            write_json(out / "trials.json", rows)
            assert run.meter[0] == run.meter[1]
    finally:
        run.close()


if __name__ == "__main__":
    main()
