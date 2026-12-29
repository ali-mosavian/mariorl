"""One-life Mario self-play with real emulator MCTS and a frozen policy.

PYTHONPATH=build/fceumm-headless:. python -m scripts.mcts_self_play runs/seed.pt --output runs/round1 --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import torch

from mario_rl.core.level_rates import LevelRates
from mario_rl.core.reward_plot import RETURN_LABEL
from mario_rl.core.reward_plot import RewardPlot
from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.environment.level_reward import discounted_return
from mario_rl.mcts import MCTSConfig
from mario_rl.mcts import MCTSExplorer
from mario_rl.models.level_policy import HISTORY
from scripts.compare_mcts import CHUNK
from scripts.compare_mcts import DEPTH
from scripts.compare_mcts import PER_PLAN
from scripts.compare_mcts import WIDTH
from scripts.compare_mcts import ChunkEnv
from scripts.compare_mcts import Snapshot
from scripts.compare_mcts import checkpoint
from scripts.compare_mcts import snapshot
from scripts.evaluate_levels import confirm_finish

if TYPE_CHECKING:
    from mario_single_env import MarioSingleEnv

type Level = tuple[int, int]
WAIT_HORIZON = 3 * HISTORY


class Proposals(ChunkEnv):
    def get_action(self, obs: np.ndarray) -> int:
        # Keep one complete greedy continuation for comparison with the other branches.
        if self.model is not None and not any(self.current.path):
            return 0
        return super().get_action(obs)


@dataclass(frozen=True, slots=True)
class Plan:
    next_state: Snapshot
    metadata: dict


def planner(sim: Proposals, simulations: int) -> MCTSExplorer:
    if simulations <= WIDTH:
        raise ValueError(f"Need more than {WIDTH} simulations to revisit a proposal")
    config = MCTSConfig(
        num_simulations=simulations,
        max_rollout_depth=DEPTH - 1,
        discount=1.0,
        rollout_policy="policy",
        value_source="rollout",
        use_prior=True,
        sequence_length=DEPTH,
    )
    return MCTSExplorer(config, sim, sim, WIDTH)


def greedy_controls(sim: Proposals, anchor: Snapshot, length: int) -> bytes:
    if sim.model is None:
        return b""
    # A terminal plan can play several chunks at once. Its first chunk may still agree with the policy.
    state = anchor
    for depth in range(1, DEPTH + 1):
        path = (0,) * depth
        if path not in sim.cache:
            sim.load_state(state)
            sim.cache[path] = sim.expand(0, path)
        state = sim.cache[path]
        if state.done or len(state.actions) >= length:
            break
    return state.actions[len(anchor.actions) :]


def choose(sim: Proposals, tree: MCTSExplorer, anchor: Snapshot, turn: int, stalled: int) -> Plan:
    sim.begin(anchor, turn)
    result = tree.explore(sim, anchor.ram)
    root = result.root
    at = len(anchor.actions)
    if root.visits != len(sim.ends) or root.visits != tree.config.num_simulations:
        raise RuntimeError("Not every simulation reached the horizon")
    wins = [s for s in sim.ends if s.won]
    live = {s.path[0] for s in sim.ends if not s.done}
    choices = [c for c in root.children if c.action in live]
    if wins:
        selected = min(wins, key=lambda s: (any(s.path), len(s.actions)))
    elif choices:
        # Against a wall the learned proposal can have a strong prior and never move.
        if stalled >= 2:
            best = max(choices, key=lambda c: (c.value, c.visits))
        else:
            best = max(choices, key=lambda c: (c.visits, c.value))
        selected = best.state
    else:
        selected = max(sim.ends, key=lambda s: (len(s.actions), s.x))
    # A proposal slot represents a sequence, not a controller button. Several
    # proposals can start with the same button. Pool their votes at this decision.
    counts = [0] * len(BUTTONS)
    for child in root.children:
        counts[child.state.actions[at]] += child.visits
    greedy = greedy_controls(sim, anchor, len(selected.actions))
    meta = {
        "at": at,
        "slot": selected.path[0],
        "n": len(selected.actions) - at,
        "visits": counts,
        "greedy": list(greedy),
        "depth": result.stats["tree_depth"],
        "q": round(float(root.value), 6),
    }
    return Plan(selected, meta)


def progressed(anchor: Snapshot, target: Snapshot) -> bool:
    return target.won or target.room != anchor.room or target.x > anchor.x + 8


def preview(sim: Proposals, anchor: Snapshot, pending: deque[Snapshot], turn: int, stalled: int) -> Plan | None:
    # Roll forward just the new tail of the prediction. A search intervention invalidates the whole tail.
    sim.begin(anchor, turn)
    sim.load_state(pending[-1] if pending else anchor)
    while len(pending) < DEPTH and not sim.current.done:
        sim.current = sim.expand(0, (0,))
        pending.append(sim.current)
    horizon = pending[min(len(pending), DEPTH) - 1]
    at = len(anchor.actions)
    blocked = stalled >= 2 and not progressed(anchor, horizon)
    waiting = not any(anchor.actions[-CHUNK:]) or not any(pending[0].actions[at:])
    if blocked and not horizon.done and waiting:
        # A timed wait may end with a run-up to the left. Look for actual progress beyond the first button.
        while not sim.current.done and not progressed(anchor, sim.current) and len(pending) * CHUNK < WAIT_HORIZON:
            sim.current = sim.expand(0, (0,))
            pending.append(sim.current)
        blocked = not progressed(anchor, sim.current)
    if not horizon.won and (horizon.done or blocked):
        pending.clear()
        return None
    target = pending.popleft()
    return Plan(target, {"at": at, "slot": 0, "visits": [], "greedy": list(target.actions[at:]), "depth": 0})


@torch.inference_mode()
def play(
    level: Level,
    delay: int,
    model: Any,
    seed: int,
    simulations: int = PER_PLAN,
    *,
    cap: int = 2600,
    render: bool = True,
    always_search: bool = False,
    campaign_env: MarioSingleEnv | None = None,
) -> dict:
    begun = time.perf_counter()
    # The live game has no restore path. Only the planning copy runs speculative inputs.
    if campaign_env is None:
        live, copy = start(level), start(level)
    else:
        live, copy = campaign_env, power_on()
        if (live.world, live.stage) != level or live.player_state != 8 or terminal(live):
            raise ValueError(f"Expected a playable campaign start on {level}")
    step = live.step_raw_render if render else live.step_raw
    sim = Proposals(copy, level, model, seed)
    tree = planner(sim, simulations)
    ready = idle(live, delay, render)
    plans = []
    pending: deque[Snapshot] = deque()
    actions = bytearray()
    stalled = frames = interventions = 0
    start_x = peak = position(live)
    digest = hashlib.blake2b(digest_size=16)
    while ready and len(actions) < cap:
        anchor = snapshot(live, bytes(actions))
        plan = None if always_search or model is None else preview(sim, anchor, pending, len(plans), stalled)
        if plan is None:
            plan = choose(sim, tree, anchor, len(plans), stalled)
        target = plan.next_state
        controls = target.actions[len(actions) : cap]
        if not controls:
            raise RuntimeError("MCTS proposed no controls")
        greedy = bytes(plan.metadata["greedy"])
        interventions += bool(greedy and controls[: len(greedy)] != greedy[: len(controls)])
        plans.append(plan.metadata | {"n": len(controls)})
        for action in controls:
            actions.append(action)
            for _ in range(FRAME_SKIP):
                step(BUTTONS[action])
                frames += 1
                digest.update(live.ram_buffer())
                if terminal(live):
                    break
            peak = max(peak, position(live))
            if terminal(live) or (live.world, live.stage) != level:
                break
        if len(target.actions) <= cap and (
            len(actions) != len(target.actions) or not np.array_equal(live.ram_buffer(), target.ram)
        ):
            raise RuntimeError(f"Live game diverged from search at {level}, decision {len(actions)}")
        if terminal(live) or (live.world, live.stage) != level:
            break
        stalled = 0 if progressed(anchor, target) else stalled + 1
    x = position(live)
    time_left = live.time
    ended = terminal(live)
    clear, reason, ending = confirm_finish(live, level, render)
    if not ready:
        reason = "died before control"
    elif len(actions) == cap and not clear:
        reason = "decision cap"
    elif not clear and (live.is_dead or live.is_dying):
        reason = "death"
    return {
        "level": level,
        "delay": delay,
        "seed": seed,
        "clear": clear,
        "discounted_return": discounted_return(len(actions), clear, terminal=ended, start_x=start_x),
        "reason": reason,
        "x": x,
        "peak": peak,
        "time": time_left,
        "frames": frames,
        "ending_frames": ending,
        "actions": list(actions),
        "plans": plans,
        "simulations": sim.finished,
        "search_frames": sim.frames,
        "inferences": sim.inferences,
        "interventions": interventions,
        "rendered": render,
        "controls_sha256": hashlib.sha256(bytes(BUTTONS[a] for a in actions)).hexdigest(),
        "verified_ram": digest.hexdigest(),
        "seconds": time.perf_counter() - begun,
    }


@dataclass(frozen=True, slots=True)
class Run:
    model: Path | None
    output: Path
    simulations: int
    seed: int
    cap: int
    always_search: bool


@lru_cache(maxsize=1)
def fingerprint(path: Path | None) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else None


def collect(run: Run, level: Level, delay: int, trial: int) -> dict:
    seed = run.seed + LEVELS.index(level) + len(LEVELS) * trial
    name = f"{level[0]}-{level[1]}-{delay:04d}-{trial:03d}.json"
    paths = [run.output / folder / name for folder in ("losses", "episodes")]
    files = [p for p in paths if p.exists()]
    if files:
        (path,) = files
        row = json.loads(path.read_text())
    else:
        model = checkpoint(run.model) if run.model else None
        row = play(level, delay, model, seed, run.simulations, cap=run.cap, always_search=run.always_search)
        row["policy_sha256"] = fingerprint(run.model)
        path = paths[int(row["clear"])]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, separators=(",", ":")) + "\n")
        tmp.replace(path)
    if (tuple(row["level"]), row["delay"], row["seed"], row["policy_sha256"]) != (
        level,
        delay,
        seed,
        fingerprint(run.model),
    ):
        raise ValueError(f"Mismatched results in {path}")
    return {k: v for k, v in row.items() if k not in ("actions", "plans")} | {"path": str(path.relative_to(run.output))}


def self_play_return(row: dict) -> float | None:
    if "discounted_return" in row:
        return row["discounted_return"]
    # Older independent runs saved the live frame count and started at spawn.
    decisions = (row["frames"] + FRAME_SKIP - 1) // FRAME_SKIP
    ended = row["reason"] not in ("decision cap", "died before control")
    return discounted_return(decisions, row["clear"], terminal=ended)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, help="Omit for unguided MCTS")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--levels", nargs="+")
    parser.add_argument("--delays", type=int, nargs="+", default=[0])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cap", type=int, default=2600)
    parser.add_argument("--simulations", type=int, default=PER_PLAN)
    parser.add_argument(
        "--always-search", action="store_true", help="Run MCTS even when the policy predicts safe progress"
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    levels = [tuple(map(int, lv.split("-"))) for lv in args.levels] if args.levels else list(LEVELS)
    if len(set(levels)) != len(levels) or not set(levels).issubset(LEVELS):
        parser.error("Expected unique levels from 1-1 to 8-4")
    if len(set(args.delays)) != len(args.delays) or min(args.delays) < 0:
        parser.error("Expected unique nonnegative delays")
    if min(args.trials, args.cap, args.workers) < 1 or args.simulations <= WIDTH:
        parser.error("Invalid number of trials, decisions, workers or simulations")
    run = Run(args.model, args.output, args.simulations, args.seed, args.cap, args.always_search or args.model is None)
    config = {
        "levels": levels,
        "delays": args.delays,
        "trials": args.trials,
        "seed": run.seed,
        "cap": run.cap,
        "simulations": run.simulations,
        "chunk": CHUNK,
        "depth": DEPTH,
        "wait_horizon": WAIT_HORIZON,
        "proposals": WIDTH,
        "always_search": run.always_search,
        "policy_sha256": fingerprint(run.model),
    }
    manifest = args.output / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
            parser.error("This output folder belongs to a different experiment")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            parser.error("Use an empty output folder")
        args.output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    for folder in ("losses", "episodes"):
        (args.output / folder).mkdir(exist_ok=True)
    rates = LevelRates()
    rewards = RewardPlot(
        args.output / "rewards.png",
        "MCTS self-play",
        ylabel=RETURN_LABEL,
        xlabel="Completed attempts",
        detail="Frozen policy. One group per start delay and search seed.",
    )
    # Finish a whole set of levels before reporting it. Short failures otherwise arrive first.
    groups: dict[tuple[int, int], list] = {}
    rows = []
    jobs = [(level, delay, trial) for trial in range(args.trials) for delay in args.delays for level in levels]
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(collect, run, *job) for job in jobs]):
            row = fut.result()
            rows.append(row)
            trial = (row["seed"] - run.seed) // len(LEVELS)
            group = groups.setdefault((row["delay"], trial), [])
            group.append((self_play_return(row), row["clear"]))
            if len(group) == len(levels):
                rewards.record(group)
            rates.record(tuple(row["level"]), row["clear"], sequence=row["controls_sha256"])
            rates.write(args.output / "levels.csv")
            print(row["path"], row["reason"], row["x"], row["simulations"], row["interventions"], flush=True)
    rewards.flush()
    rows.sort(key=lambda r: r["path"])
    (args.output / "attempts.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("Clears", sum(row["clear"] for row in rows), "/", len(rows))


if __name__ == "__main__":
    main()
