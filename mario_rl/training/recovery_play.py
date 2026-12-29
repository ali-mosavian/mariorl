"""Online MCTS intervention games. The live emulator only advances."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.environment.level_reward import discounted_return
from mario_rl.mcts.recovery import search
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import buttons
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import roll
from mario_rl.training.interventions import Trial
from mario_rl.training.interventions import seed_for
from mario_rl.training.recovery_eval import by_level
from mario_rl.training.recovery_eval import checkpoint
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv


def play(
    policy: Any,
    trial: Trial,
    seed: int,
    simulations: int,
    *,
    cap: int = 1100,
    roots: int = 2,
    render: bool = True,
    forecast: bytes | None = None,
    tracking: bool = False,
) -> dict:
    if roots not in (1, 2) or not 0 <= trial.at < cap - 1:
        raise ValueError("Expected one or two search roots after the intervention")
    level = trial.level
    live = start(level)
    saved = {} if tracking and forecast else None
    before = roll(policy, level, [live], trial.at + 1, trials=[trial], render=render, before_trial=saved)[0]
    origin = saved[0] if saved else trial.delay
    prefix = decode(before["actions"])
    trees = []
    frames = before["frames"]
    peak = before["peak"]
    row = before
    for i in range(roots):
        if terminal(live) or row["outcome"] != End.LIMIT:
            break
        tree = search(
            policy,
            live,
            level,
            prefix,
            seed=seed_for(seed, i),
            simulations=simulations,
            budget=cap - len(prefix),
            forecast=(forecast, origin) if i == 0 and forecast and before["changed"] else None,
        )
        trees.append(tree)
        selected = tree["branches"][tree["chosen"]]
        remaining = decode(selected["actions"])
        # If the first tree has no solution, play its greedy preview up to an earlier decision before danger.
        partial = i + 1 < roots and selected["outcome"] in (End.DEATH, End.STALL, End.TIMEOUT) and len(remaining) > 8
        if partial:
            lookback = min(len(remaining) - 1, 10 + seed % 15)
            remaining = remaining[:-lookback]
        row = roll(policy, level, [live], len(remaining), prefix=prefix, overrides=[remaining], render=render)[0]
        if partial:
            if row["outcome"] != End.LIMIT:
                raise RuntimeError("The live game diverged before the next root")
        else:
            for field in ("actions", "frames", "ending_frames", "ram", "x"):
                if row[field] != selected[field]:
                    raise RuntimeError(f"Live {field} disagrees with search at {trial}")
            if row["outcome"] == End.LIMIT and selected["outcome"] == End.STALL:
                row["outcome"] = End.STALL
            if row["outcome"] != selected["outcome"]:
                raise RuntimeError("Planning and playing disagree about the terminal state")
        frames += row["frames"]
        peak = max(peak, row["peak"])
        prefix += remaining
        if not partial:
            break
    outcome = row["outcome"]
    won = outcome == End.WIN
    baseline = trees[0]["branches"][trees[0]["base"]]["outcome"] if trees else outcome
    return {
        **before,
        **row,
        "clear": won,
        "seed": seed,
        "frames": frames,
        "peak": peak,
        "actions": buttons(prefix),
        "controls_sha256": hashlib.sha256(bytes(BUTTONS[a] for a in prefix)).hexdigest(),
        "discounted_return": discounted_return(len(prefix), won, terminal=outcome in (End.WIN, End.DEATH, End.TIMEOUT)),
        "greedy_outcome": baseline,
        "trees": trees,
        "simulations": len(trees) * simulations,
    }


def run_game(
    path: Path,
    sha: str,
    trial: Trial,
    seed: int,
    simulations: int,
    roots: int,
    cap: int,
    out: Path,
    forecast: bytes | None,
    tracking: bool = False,
) -> dict:
    target = out / (trial.name + ".json")
    if target.exists():
        row = read(target)
    else:
        policy = checkpoint(path, sha)
        started = time.process_time()
        row = play(policy, trial, seed, simulations, cap=cap, roots=roots, forecast=forecast, tracking=tracking)
        if forecast is not None:
            row["motion_probes"] = sum(b.get("motion_probes", 0) for t in row["trees"] for b in t["branches"])
            first = row["trees"][0] if row["trees"] else None
            row["repair"] = first["branches"][first["chosen"]].get("proposal") if first else None
        row.update(cpu=time.process_time() - started, policy_sha256=sha)
        save(target, row)
    if (
        row["policy_sha256"] != sha
        or row["seed"] != seed
        or tuple(row["level"]) != trial.level
        or row["delay"] != trial.delay
        or row["requested"] != trial.at
    ):
        raise ValueError(f"Wrong trial in {target}")
    if row["intended"] >= 0 and row["forced"] != trial.execute(row["intended"]):
        raise ValueError(f"Wrong intervention in {target}")
    return {k: v for k, v in row.items() if k not in ("actions", "trees")} | {
        "file": target.name,
        "digest": digest(target),
    }


def collect(
    path: Path,
    trials: list[Trial],
    out: Path,
    workers: int,
    *,
    seed: int,
    simulations: int,
    roots: int = 2,
    cap: int = 1100,
    forecasts: Path | None = None,
    tracking: bool = False,
) -> list[dict]:
    out.mkdir(exist_ok=True, parents=True)
    sha = digest(path)
    config = {
        "checkpoint": sha,
        "jobs": [asdict(t) for t in trials],
        "seed": seed,
        "simulations": simulations,
        "roots": roots,
        "cap": cap,
    }
    manifest = out / "run.json"
    plans = {}
    if tracking:
        if forecasts is None:
            raise ValueError("Tracking requires a forecast")
        config["tracking"] = True
    if forecasts is not None:
        clean = read(forecasts)
        if clean["config"]["checkpoint"] != sha or simulations < 12:
            raise ValueError("Forecasts need the current policy and at least 12 simulations")
        for r in clean["rows"]:
            if r["requested"] >= 0:
                raise ValueError("Forecast used an intervention")
            plans[tuple(r["level"]), r["delay"]] = decode(r["actions"]) if r["clear"] else None
        if set(plans) != {(t.level, t.delay) for t in trials}:
            raise ValueError("Incomplete forecast starts")
        config["forecasts"] = digest(forecasts)
    if not trials or len({t.name for t in trials}) != len(trials):
        raise ValueError("Expected a nonempty collection of distinct trials")
    if manifest.exists():
        if read(manifest) != json.loads(json.dumps(config)):
            raise ValueError("Different checkpoint or search settings for existing games")
    elif any(out.iterdir()):
        raise ValueError("Refusing to mix unlabelled search data")
    else:
        save(manifest, config)
    rows = []
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pending = [
            pool.submit(
                run_game,
                path,
                sha,
                t,
                seed_for(seed, t.name),
                simulations,
                roots,
                cap,
                out,
                plans.get((t.level, t.delay)),
                tracking,
            )
            for t in trials
        ]
        for fut in as_completed(pending):
            rows.append(fut.result())
            if len(rows) % 16 == 0 or len(rows) == len(trials):
                write_csv(out / "levels.csv", by_level(rows))
                print(
                    out.parent.name,
                    "games",
                    len(rows),
                    "/",
                    len(trials),
                    "stall-limited preview",
                    sum(r["greedy_outcome"] == End.WIN for r in rows),
                    "guided",
                    sum(r["clear"] for r in rows),
                    "cpu",
                    round(sum(r["cpu"] for r in rows), 1),
                    flush=True,
                )
    rows.sort(key=lambda r: r["file"])
    save(out / "attempts.json", rows)
    return rows
