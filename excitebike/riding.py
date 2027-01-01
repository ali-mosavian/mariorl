"""Collect real races with MCTS. Only inputs executed on the live console spend the frame budget."""

from __future__ import annotations

import hashlib
import random
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED
from zipfile import ZipFile

import numpy as np

from .branches import Outcome
from .checkpoint import ActorSource
from .evaluate import CONFIRM_DELAYS
from .evaluate import CONFIRM_MISTAKES
from .evaluate import CONFIRM_SHIFTS
from .evaluate import HELD_OUT
from .evaluate import LARGE_SHIFTS
from .evaluate import MISTAKES
from .game import COURSES
from .game import LIMIT
from .game import PERIOD
from .game import Game
from .game import Race
from .game import Result
from .game import buttons
from .game import finish_reward
from .game import next_race
from .game import rom_path
from .game import start
from .game import velocity
from .value_search import DEPTH
from .value_search import Actor
from .value_search import Ledger
from .value_search import actor
from .value_search import decide
from .value_search import value_reversals

DEV_DELAYS = (1, 9, 24, 47, 67, 87, 136, 158, 191, 220)
DEV_TILTS = (20, 53, 86, 116, 154)
DELAYS = tuple(d for d in range(256) if d not in DEV_DELAYS + HELD_OUT + LARGE_SHIFTS + CONFIRM_DELAYS + CONFIRM_SHIFTS)
TILTS = tuple(d for d in range(12, 176) if d not in DEV_TILTS + MISTAKES + CONFIRM_MISTAKES)


@dataclass(frozen=True, slots=True)
class Lookahead:
    depth: int = DEPTH
    deep_finals: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.depth not in (2, DEPTH):
            raise ValueError("Invalid search depth")
        if set(self.deep_finals) - {f"{m}{t}" for m, t in COURSES}:
            raise ValueError("Unknown final")

    def for_race(self, mode: str, track: int, final: bool) -> int:
        return DEPTH if final and f"{mode}{track}" in self.deep_finals else self.depth


FULL_SEARCH = Lookahead()


def write_archive(path: Path, **arrays: object) -> None:
    # NumPy's default compression spends several times longer finding matches in repeated NES RAM.
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for name, value in arrays.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)


def ride(
    env: Game,
    rendered: Game,
    sim: Game,
    model: Actor,
    rng: random.Random,
    folder: Path,
    tag: str,
    budget: int,
    explore: bool,
) -> tuple[Result, dict]:
    race = Race(env)
    log = Ledger(model.depth)
    actions = []
    explored = []
    forced = []
    tilt = rng.choice(TILTS) if explore and rng.random() < 0.45 else -1
    controls = bytearray()
    while not race.done and race.frames < budget:
        i = len(actions)
        action, probe = decide(env, sim, model, rng, log, i, clean=race.clean, explore=explore)
        actions.append(action)
        explored.append(probe)
        forced.append(i == tilt)
        pad = buttons(action, forced[-1])[: budget - race.frames]
        before = race.frames
        if log.transitions.native(sim).reuse_clean(env, pad):
            race.frames += PERIOD
            race.pace.previous = velocity(race.ram)
        else:
            race.play(pad)
        controls.extend(pad[: race.frames - before])
    cut = not race.done
    result = Result(race.race, 0, None, race.crashes, race.overheats, race.frames) if cut else race.result()
    n = len(actions)
    roots = log.states[log.indices[:n, 0, 0]]
    check = Race(rendered, render=True)
    for i, observation in enumerate(roots):
        if not np.array_equal(check.ram, observation):
            raise RuntimeError(f"Different live and rendered observations: {tag} / {i}")
        check.play(controls[i * PERIOD : (i + 1) * PERIOD])
    if check.frames != len(controls) or check.frames != result.frames or check.done == cut:
        raise RuntimeError(f"Incorrect frame count: {tag}")
    if check.pace != race.pace or (cut and not np.array_equal(check.ram, race.ram)):
        raise RuntimeError(f"Different partial race: {tag}")
    if not cut and check.result() != result:
        raise RuntimeError(f"Different rendered result: {tag}")
    reward = finish_reward(result.rank, race.clean)
    filename = f"{tag}-{race.race}.npz"
    trace = log.trace[:n]
    indices = log.indices[:n]
    outcomes = log.outcomes[:n]
    if not np.array_equal(indices >= 0, trace["inputs"][..., 0] > 0):
        raise RuntimeError("Missing rollout decisions")
    write_archive(
        folder / "demos" / filename,
        ram=roots,
        actions=np.array(actions, np.uint8),
        forced=forced,
        explored=explored,
        rank=result.rank or 0,
        trace=trace,
        visits=log.visits[:n],
        recommended=log.recommended[:n],
        policy=log.policy[:n],
        frames=result.frames,
        cutoff=cut,
        reward=reward,
        slowdowns=race.slowdowns,
        clean=race.clean,
    )
    write_archive(
        folder / "branches" / filename,
        states=log.states[: log.size],
        indices=indices,
        values=log.values[:n],
        outcomes=outcomes,
        ranks=log.ranks[:n],
    )
    return result, dict(
        **asdict(result),
        file=filename,
        cutoff=cut,
        first=result.won,
        roots=n,
        explored=sum(explored),
        reward=reward,
        clean_first=race.clean and result.won,
        slowdowns=race.slowdowns,
        forced=sum(forced),
        inputs=hashlib.sha256(controls).hexdigest(),
        rollouts=trace.size,
        decisions=int((indices >= 0).sum()),
        value_changes=int(value_reversals(trace, outcomes, log.recommended[:n]).sum()),
        policy_changes=int((log.policy[:n] != log.recommended[:n]).sum()),
        outcomes={o.name: int((outcomes == o).sum()) for o in Outcome},
    )


def legs(track: int, rehearse: bool) -> int:
    return 6 if rehearse and track == 1 else 2


def episode(
    model: ActorSource,
    folder: Path,
    index: int,
    mode: str,
    track: int,
    delay: int,
    seed: int,
    budget: int = 2 * LIMIT,
    rehearse: bool = False,
    plan: Lookahead = FULL_SEARCH,
) -> list[dict]:
    env = start(mode, track, delay)
    rendered = start(mode, track, delay, True, capture_rgb=False)
    sim = Game(rom_path())
    rng = random.Random(seed)
    rows = []
    for leg in range(legs(track, rehearse)):
        if leg:
            next_race(env, track)
            next_race(rendered, track, True)
        depth = plan.for_race(mode, track, bool(leg))
        result, record = ride(
            env, rendered, sim, actor(model, depth), rng, folder, f"{mode}{track}-{delay}-{index}", budget, not rehearse
        )
        if plan != FULL_SEARCH:
            record["depth"] = depth
        rows.append(dict(index=index, mode=mode, track=track, delay=delay, seed=seed, **record))
        budget -= result.frames
        if not result.advances or budget == 0:
            break
        if leg:
            track += 1
    return rows
