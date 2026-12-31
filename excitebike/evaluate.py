"""Greedy power-on tests. The only emulator steps are the frames actually played."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json

from .game import COURSES
from .game import Action
from .game import Race
from .game import buttons
from .game import finish_reward
from .game import next_race
from .game import rom_path
from .game import start
from .policy import encode
from .policy import load

HELD_OUT = (3, 5, 7, 13, 17, 21, 23, 27, 29, 31)
LARGE_SHIFTS = (59, 73, 91, 107, 131, 157, 179, 211, 239, 263)
MISTAKES = tuple(range(24, 178, 17))
CONFIRM_DELAYS = (12, 15, 25, 33, 35, 37, 39, 41, 43, 45)
CONFIRM_SHIFTS = (56, 68, 82, 96, 112, 144, 168, 190, 224, 250)
CONFIRM_MISTAKES = tuple(range(16, 170, 17))


class Greedy:
    @torch.inference_mode()
    def __init__(self, path: Path) -> None:
        policy = load(path)
        self.course = policy.course is not None
        inputs = policy.inputs(np.zeros(2048, np.uint8))
        self.model = torch.jit.freeze(torch.jit.trace(policy, inputs, check_trace=False), optimize_numerics=False)
        self.actions: dict[tuple[bytes, bytes], Action] = {}

    @torch.inference_mode()
    def act(self, ram: np.ndarray) -> Action:
        x, tiles, _ = encode(ram, course=self.course)
        key = x.tobytes(), tiles.tobytes()
        if (action := self.actions.get(key)) is not None:
            return action
        throttle, steer = self.model(torch.from_numpy(x), torch.from_numpy(tiles))
        if len(self.actions) >= 16384:
            self.actions.clear()
        action = int(throttle.argmax()) + 1, int(steer.argmax())
        self.actions[key] = action
        return action


player = lru_cache(maxsize=1)(Greedy)


def play(
    path: Path | None,
    mode: str,
    track: int,
    delay: int,
    render: bool = True,
    mistake: int = -1,
    campaign: bool = False,
    target: str = "challenge",
) -> list[dict]:
    env = start(mode, track, delay, render, capture_rgb=False)
    policy = player(path) if path else None
    results = []
    for leg in range(6 if campaign else 2):
        if leg:
            next_race(env, track, render)
        race = Race(env, render)
        index = 0
        changed = False
        inputs = hashlib.sha256()
        while not race.done:
            action = policy.act(race.ram) if policy is not None else (1, 0)
            intervene = index == mistake and race.race == target
            controls = buttons(action, intervene)
            changed |= intervene
            before = race.frames
            race.play(controls)
            inputs.update(controls[: race.frames - before])
            index += 1
        result = race.result()
        results.append(
            dict(
                mode=mode,
                track=track,
                delay=delay,
                mistake=mistake,
                changed=changed,
                inputs=inputs.hexdigest(),
                slowdowns=race.slowdowns,
                clean_first=race.clean and result.won,
                reward=finish_reward(result.rank, race.clean),
                **asdict(result),
            )
        )
        if not result.advances:
            break
        if campaign and leg:
            track += 1
    return results


def summary(rows: list[dict]) -> dict:
    starts = [r for r in rows if r["race"] == "challenge"]
    finals = [r for r in rows if r["race"] == "final"]
    wins = {(r["mode"], r["track"], r["delay"], r["mistake"]) for r in finals if r["rank"] == 1}
    return dict(
        starts=len(starts),
        challenges=sum(r["rank"] == 1 for r in starts),
        finals_reached=len(finals),
        finals=sum(r["rank"] == 1 for r in finals),
        pairs=sum(r["rank"] == 1 and (r["mode"], r["track"], r["delay"], r["mistake"]) in wins for r in starts),
        crashes=sum(r["crashes"] for r in rows),
        overheats=sum(r["overheats"] for r in rows),
        slowdowns=sum(r["slowdowns"] for r in rows),
        clean_firsts=sum(r["clean_first"] for r in rows),
        reward=sum(r["reward"] for r in rows),
    )


def test_cases(path: Path | None, delays: tuple[int, ...], render: bool = True) -> list[tuple]:
    return [(path, mode, track, d, render) for d in delays for mode, track in COURSES]


def trials(run: Run, groups: dict[str, list[tuple]]) -> dict[str, list[list[dict]]]:
    # The two continuous campaigns run six races each. Start them before the
    # short cases and keep their original result order for the campaign audit.
    order = sorted(groups, key=lambda group: group != "campaigns")
    work = (case for group in order for case in groups[group])
    results = iter(run.map(play, work))
    completed = {group: [next(results) for _ in groups[group]] for group in order}
    return {group: completed[group] for group in groups}


def report(run: Run, path: Path, out: Path, *, confirm: bool = False) -> dict:
    delays, shifts, mistakes = (
        (CONFIRM_DELAYS, CONFIRM_SHIFTS, CONFIRM_MISTAKES) if confirm else (HELD_OUT, LARGE_SHIFTS, MISTAKES)
    )
    by_suite = {}
    groups = {
        "standard": test_cases(path, (0,)),
        "delays": test_cases(path, delays),
        "large_shifts": test_cases(path, shifts),
        "tilt_challenge": [(path, m, t, 0, True, i) for i in mistakes for m, t in COURSES],
        "tilt_final": [(path, m, t, 0, True, i, False, "final") for i in mistakes for m, t in COURSES],
        "campaigns": [(path, mode, 1, 0, True, -1, True) for mode in "AB"],
    }
    with run.stage(f"{out.name} greedy evaluation"):
        results = trials(run, groups)
        campaigns = results.pop("campaigns")
        for name, sequences in results.items():
            rows = [row for seq in sequences for row in seq]
            totals = summary(rows)
            count = sum(row["changed"] for row in rows)
            if name.startswith("tilt") and count != len(groups[name]):
                raise ValueError(f"{name} only changed {count}/{len(groups[name])} inputs")
            by_suite[name] = dict(
                **totals,
                changed=count,
                courses={
                    f"{m}{t}": summary([row for row in rows if (row["mode"], row["track"]) == (m, t)])
                    for m, t in COURSES
                },
            )
            write_json(out / f"{name}.json", rows)
            print(name, totals, flush=True)
        write_json(out / "campaigns.json", campaigns)
        by_suite["campaigns"] = [[row["rank"] for row in rows] for rows in campaigns]
    by_suite["policy_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(out / "results.json", by_suite)
    return by_suite


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--confirm", action="store_true", help="Use a second set of delays and mistake timings")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        report(run, args.policy, args.out, confirm=args.confirm)
    finally:
        run.close()


if __name__ == "__main__":
    main()
