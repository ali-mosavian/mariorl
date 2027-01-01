"""Explore a spatial archive with short native MCTS searches, retaining every rollout."""

from __future__ import annotations

import random
import time
from pathlib import Path

from frontier import Curriculum
from frontier import Frontier
from frontier import Search
from frontier import measure

from mario_rl.outcomes import Result
from smb3.collect import Start
from smb3.collect import Trial
from smb3.collect import package
from smb3.episode import verify
from smb3.game import Console
from smb3.observation import Scene
from smb3.policy import actor
from smb3.search import Node
from smb3.traces import Trace


def propose(
    level: Start,
    path: Path,
    out: Path,
    index: int,
    seed: int,
    plans: int,
    sims: int,
    spec: str,
    phase: Curriculum,
    priors: list[Path],
) -> dict:
    began = time.monotonic()
    g = Console()
    if not g.env.jit_active:
        raise RuntimeError("The search curriculum requires a JIT-enabled build")
    g.load(level.state)
    initial = measure(g, Node(g.save(), Scene.read(g), 0), b"", phase=phase)
    rng = random.Random(seed)
    trace = Trace()
    task = Search(g, level.course, rng, trace, actor(path), None)
    task.phase = phase
    frontier = Frontier(rng, phase)
    args = spec.split(":")
    room = args[1] if len(args) > 1 else "*"
    task.waypoint = (room, int(args[2]), int(args[3])) if len(args) > 3 else None
    depth = int(args[4]) if len(args) > 4 else 240
    stride = 48 if phase == Curriculum.MOVEMENT else 12
    if not priors or phase == Curriculum.MOVEMENT:
        frontier.push(initial)
    for old in priors:
        prior = old.read_bytes()
        g.load(level.state)
        offset = 0 if phase == Curriculum.MOVEMENT else max(0, len(prior) - depth)
        g.replay(prior[:offset])
        for stop in range(offset, len(prior), stride):
            block = prior[stop : stop + stride]
            g.replay(block)
            if g.signal():
                break
            history = prior[: stop + len(block)]
            entry = measure(g, Node(g.save(), Scene.read(g), block[-1]), history, task.waypoint, phase)
            if room == "*" or entry.node.scene.room.hex() == room:
                frontier.remember(entry)
    if not frontier.points:
        frontier.push(initial)
    won = False
    live = extra = b""
    name = level.course.name
    for i in range(plans):
        pads = task.expand(frontier.choose(), frontier, sims)
        if pads:
            won, extra, live = verify(level.state, level.course, pads, g.save())
            assert won
            (out / f"{name}.{seed}.buttons").write_bytes(pads)
            (out / f"{name}.{seed}.samples").write_bytes(live)
            break
        if (i + 1) % 500 == 0:
            print(name, seed, i + 1, len(frontier.points), frontier.progress, flush=True)
    records = {}
    for p in frontier.points.values():
        room = p.node.scene.room.hex()
        if room not in records or p.merit > records[room].merit:
            records[room] = p
    for room, p in records.items():
        (out / f"{name}.{seed}.{room}.route").write_bytes(p.pads)
    best = max(frontier.points.values(), key=lambda p: p.merit)
    (out / f"{name}.{seed}.best").write_bytes(best.pads)
    trial = Trial(index, seed, 0, 16000, sims)
    row, data = package(level, trial, trace, Result.WIN if won else Result.CUTOFF, live, len(extra))
    (out / "traces" / f"{index}.z").write_bytes(data)
    row.update(plans=i + 1, cells=len(frontier.points), progress=frontier.progress, elapsed=time.monotonic() - began)
    print("END", name, seed, row["result"], row["frames"], i + 1, frontier.progress, flush=True)
    return row
