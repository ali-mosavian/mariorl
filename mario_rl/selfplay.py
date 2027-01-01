"""Spend search budget during training only. Recheck every selected route without restoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .demos import name
from .demos import read
from .demos import record
from .evaluate import CAP
from .evaluate import model
from .game import BUTTONS
from .game import LEVELS
from .game import Level
from .game import advance
from .game import idle
from .game import start
from .practice import Opening
from .practice import opening
from .routes import repair
from .search import plan_chunk
from .search import reward
from .trajectories import Snapshot
from .trajectories import Trace
from .trajectories import moving


def play(out: Path, level: Level, delay: int, use_value: bool = False) -> dict:
    tag = f"{name(level)}-{delay:03d}"
    policy = model(out / "pretrained.pt")
    seed = 314 + LEVELS.index(level) + 32 * delay
    live = start(level)
    if not idle(live, delay):
        raise ValueError((level, delay))
    sim = start(level)
    trace = Trace(out / "feedback" / "selfplay" / f"{tag}.npz", level, delay)
    anchor = initial = Snapshot.take(live, b"", level)
    turn = stalled = changes = 0
    while not anchor.done and len(anchor.actions) < CAP:
        result = plan_chunk(sim, trace, anchor, seed, turn, policy, stalled, use_value=use_value)
        turn += 1
        if result is None:
            break
        prefix = len(anchor.actions)
        for action in result.actions[prefix:]:
            if advance(live, action):
                break
        if not np.array_equal(live.ram_buffer(), result.ram):
            raise RuntimeError("Search and live NES diverged")
        changes += result.actions[prefix] != policy.action(anchor.ram, anchor.actions)
        stalled = 0 if moving(anchor, result) else stalled + 1
        anchor = Snapshot.take(live, result.actions, level)
        if stalled > 22:
            break
    actions = anchor.actions if anchor.won else repair(trace, initial, anchor.actions, seed, 1800)
    trace.save()
    if actions:
        env = start(level)
        if not idle(env, delay, True):
            raise RuntimeError("Bad live start")
        record(out / "selfplay" / f"{tag}.npz", env, level, delay, actions)
    return dict(
        level=level,
        delay=delay,
        clear=bool(actions),
        guided=anchor.won,
        first_button_changes=changes,
        exploration=dict(trace.exploration),
        simulations=len(trace.leaves),
        decisions=len(actions),
    )


def late_opening(out: Path, delay: int) -> dict:
    level = (1, 2)
    tag = f"{name(level)}-{delay:03d}"
    # At the last four delays the enemy is already inside the learned approach distance.
    # Hold the continuation fixed so each comparison changes only the first press.
    ref = 4 + delay % 4
    old = opening(level, ref, Opening.STILL)[1]
    prefix = opening(level, delay, Opening.STILL)[1]
    hint = read(out / "practice" / f"1-2-{ref:03d}.npz")
    if not hint.startswith(old):
        raise RuntimeError("Mismatched timing phase")
    actions = prefix + hint[len(old) :]
    env = start(level)
    if not idle(env, delay):
        raise ValueError(delay)
    anchor = Snapshot.take(env, b"", level)
    trace = Trace(out / "feedback" / "openings" / f"{tag}.npz", level, delay)
    root = trace.root(anchor)
    winners = []
    for button in range(len(BUTTONS)):
        env.load_state(anchor.state)
        controls = bytes([button]) + actions[1:]
        edge = trace.edge(root, anchor)
        ram = env.ram_buffer()
        for i, k in enumerate(controls, 1):
            if trace.step(env, ram, k):
                controls = controls[:i]
                break
        end = Snapshot.take(env, controls, level)
        trace.finish(edge, anchor, end, reward(anchor, end))
        if end.won:
            winners.append(button)
    trace.save()
    if actions[0] not in winners:
        raise RuntimeError(f"No verified opening at {delay}")
    env = start(level)
    if not idle(env, delay, True):
        raise RuntimeError("Bad late start")
    record(out / "openings" / f"{tag}.npz", env, level, delay, actions)
    return dict(delay=delay, tried=len(BUTTONS), wins=winners, chosen=actions[0])
