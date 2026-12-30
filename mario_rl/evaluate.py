"""Greedy CPU inference from live RAM. No search, replays or predicted future frames."""

from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .game import BUTTONS
from .game import FRAME_SKIP
from .game import LEVELS
from .game import Game
from .game import Level
from .game import confirm_finish
from .game import enter_level
from .game import idle
from .game import position
from .game import power_on
from .game import start
from .game import terminal
from .policy import PAD
from .policy import Policy
from .rewards import episode_return
from .runtime import Run
from .runtime import cores
from .runtime import write_json

STARTS = tuple(range(316))
CAP = 2600


@lru_cache(maxsize=1)
def model(path: Path) -> Policy:
    return Policy.load(path)


class Video:
    def __init__(self, env: Game) -> None:
        self.env = env
        self.buttons = hashlib.sha256()
        self.pixels = hashlib.sha256()
        self.frames = 0

    def __getattr__(self, key: str) -> Any:
        return getattr(self.env, key)

    def step_raw_render(self, buttons: int) -> None:
        self.env.step_raw_render(buttons)
        self.frames += 1
        self.buttons.update(bytes([buttons]))
        self.pixels.update(self.env.screen_buffer())


@torch.inference_mode()
def play(
    policy: Policy,
    envs: list[Game],
    level: Level,
    delays: tuple[int, ...],
    render: bool,
    *,
    mistakes: tuple[tuple[int, int], ...] = (),
) -> list[dict]:
    count = len(envs)
    if mistakes and len(mistakes) != count:
        raise ValueError("Expected one forced input per start")
    intended: list[int | None] = [None] * count
    active = [i for i, (env, d) in enumerate(zip(envs, delays, strict=True)) if idle(env, d, render)]
    steps = [env.step_raw_render if render else env.step_raw for env in envs]
    starts = [position(env) for env in envs]
    frames = [0] * count
    traces = [bytearray() for _ in envs]
    past = np.full(count, PAD, np.uint8)
    ram = [env.ram_buffer() for env in envs]
    while active:
        actions = policy.choose(np.stack([ram[i] for i in active]), past[active])
        if mistakes:
            for j, i in enumerate(active):
                decision, button = mistakes[i]
                if len(traces[i]) == decision:
                    intended[i] = int(actions[j])
                    actions[j] = button
        past[active] = actions
        continuing = []
        for i, a in zip(active, actions, strict=True):
            traces[i].append(a)
            env = envs[i]
            buttons = BUTTONS[a]
            for _ in range(FRAME_SKIP):
                steps[i](buttons)
                frames[i] += 1
                if terminal(env):
                    break
            if len(traces[i]) < CAP and not terminal(env) and (env.world, env.stage) == level:
                continuing.append(i)
        active = continuing
    rows = []
    for i, env in enumerate(envs):
        actions = traces[i]
        digest = hashlib.sha256(ram[i]).hexdigest()
        x = position(env)
        won, reason, ending = confirm_finish(env, level, render)
        dead = env.is_dead or env.is_dying
        rows.append(
            dict(
                level=level,
                delay=delays[i],
                clear=won,
                outcome="win" if won else "death" if dead else "cutoff",
                x=x,
                frames=frames[i],
                ending_frames=ending,
                decisions=len(actions),
                ram=digest,
                reason=reason,
                discounted_return=episode_return(starts[i], len(actions), won, dead),
                actions="".join(map(str, actions)),
                controls_sha256=hashlib.sha256(bytes(BUTTONS[a] for a in actions)).hexdigest(),
            )
        )
        if mistakes:
            decision, button = mistakes[i]
            rows[-1].update(decision=decision, button=button, intended=intended[i])
    return rows


def independent(checkpoint: Path, level: Level, delays: tuple[int, ...], render: bool) -> list[dict]:
    return play(model(checkpoint), [start(level) for _ in delays], level, delays, render)


def campaign(checkpoint: Path, delay: int) -> list[dict]:
    policy = model(checkpoint)
    env = power_on()
    rows = []
    for i, level in enumerate(LEVELS):
        video = Video(env)
        entry = enter_level(video, level, True)
        row = play(policy, [video], level, (delay if i == 0 else 0,), True)[0]
        rows.append(
            dict(
                row,
                entry_frames=entry,
                live_frames=video.frames,
                live_sha256=video.buttons.hexdigest(),
                rgbx_sha256=video.pixels.hexdigest(),
            )
        )
        if not row["clear"]:
            break
    return rows


def sweep(run: Run, checkpoint: Path, delays: tuple[int, ...], render: bool) -> list[dict]:
    jobs = [(checkpoint, level, group, render) for group in batched(delays, 32) for level in LEVELS]
    return [row for rows in run.map(independent, jobs) for row in rows]


def report(rows: list[dict], delays: tuple[int, ...]) -> dict:
    if len(rows) != len(LEVELS) * len(delays) or {(r["level"], r["delay"]) for r in rows} != {
        (lv, d) for lv in LEVELS for d in delays
    }:
        raise ValueError("Incomplete start coverage")
    wins = {}
    for lv in LEVELS:
        misses = sorted(row["delay"] for row in rows if row["level"] == lv and not row["clear"])
        wins[f"{lv[0]}-{lv[1]}"] = dict(wins=len(delays) - len(misses), attempts=len(delays), misses=misses)
    return dict(
        clears=sum(r["clear"] for r in rows),
        starts=len(rows),
        perfect_levels=sum(not r["misses"] for r in wins.values()),
        levels=wins,
    )


def evaluate(run: Run, checkpoint: Path, out: Path) -> dict:
    with run.stage("rendered zero delay"):
        zero = sweep(run, checkpoint, (0,), True)
        print(f"Zero delay {sum(r['clear'] for r in zero)}/32", flush=True)
        if all(r["clear"] for r in zero):
            run.milestones.setdefault("all_32_rendered", run.elapsed)
    with run.stage("one-life games"):
        games = run.map(campaign, [(checkpoint, d) for d in (0, 1)])
        clears = [sum(row["clear"] for row in game) for game in games]
        if all(n == len(LEVELS) for n in clears):
            run.milestones.setdefault("both_campaigns", run.elapsed)
        write_json(out / "campaigns.json", games)
        print(f"Campaigns {clears}", flush=True)
    with run.stage("rendered delays 1-315"):
        rows = zero + sweep(run, checkpoint, STARTS[1:], True)
        summary = report(rows, STARTS)
        summary["campaigns"] = clears
        summary["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if summary["perfect_levels"] == len(LEVELS):
            run.milestones.setdefault("perfect_sweep", run.elapsed)
        print(f"Clears {summary['clears']}/{summary['starts']}", flush=True)
        write_json(out / "summary.json", summary)
        write_json(out / "starts.json", rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    args = parser.parse_args()
    run = Run(args.out, args.workers)
    try:
        evaluate(run, args.checkpoint, args.out)
    finally:
        run.close()


if __name__ == "__main__":
    main()
