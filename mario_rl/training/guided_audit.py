"""Evaluate different search policies from the exact same post-error emulator snapshots."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.mcts.recovery import search
from mario_rl.mcts.recovery import snapshot
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import pad
from mario_rl.mcts.rollout import roll
from mario_rl.models.level_policy import policy_inputs
from mario_rl.models.recovery import RecoveryPolicy
from mario_rl.training.interventions import seed_for
from mario_rl.training.recovery_data import targets
from mario_rl.training.recovery_eval import checkpoint
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv

SEARCH_CAP = 1100


def comparison(predictions: list[list[float]], labels: list[list[int]]) -> dict:
    scores = np.asarray(predictions)
    outcomes = np.asarray(labels)
    observed = outcomes >= 0
    error = np.square(scores[observed] - outcomes[observed])
    # Compare controls within a state. Easy and hard levels never form a pair.
    mixed = (outcomes == 1).any(1) & (outcomes == 0).any(1)
    pairs = []
    for p, y in zip(scores[mixed], outcomes[mixed], strict=True):
        diff = p[y == 1, None] - p[None, y == 0]
        pairs.append(float(((diff > 0) + 0.5 * (diff == 0)).mean()))
    return {
        "observed": int(observed.sum()),
        "brier": float(error.mean()) if len(error) else None,
        "mixed": len(pairs),
        "rank": fmean(pairs) if pairs else None,
    }


@torch.inference_mode()
def one(path: Path, folder: Path, config: dict, trial: dict) -> dict:
    level = tuple(trial["level"])
    controls = decode(trial["actions"])
    prefix = controls[: trial["requested"] + 1]
    if not trial["changed"] or prefix[-1] != trial["forced"] or len(controls) == len(prefix):
        raise ValueError("Need a live, genuinely changed intervention")
    name = "%d-%d-%04d" % (*level, trial["delay"])
    file = folder / f"{name}.json"
    if file.exists():
        saved = read(file)
        if saved["config"] != config or saved["prefix"] != list(prefix):
            raise ValueError(f"Stale audit entry {file}")
        return saved["metrics"]
    policy = checkpoint(path, config["checkpoint"])
    env = start(level)
    if not idle(env, trial["delay"], True):
        raise ValueError("Died before the original intervention")
    before = roll(None, level, [env], len(prefix), overrides=[prefix], render=True)[0]
    if before["outcome"] != End.LIMIT:
        raise ValueError("Terminal before search")
    estimates = None
    if isinstance(policy, RecoveryPolicy) and policy.estimates:
        h = pad(prefix)[None]
        inputs = policy_inputs(policy, env.ram_buffer()[None], h)
        _, q, risk = policy.analyze(torch.from_numpy(inputs), torch.from_numpy(h))
        estimates = (q[0].tolist(), risk[0].tolist())
    original = getattr(policy, "estimates", False)
    started = time.process_time()
    forecast = None
    if config.get("forecast"):
        # This extra rollout pays for recreating the state immediately before the changed input.
        original_state = env.save_state()
        sim = start(level)
        if not idle(sim, trial["delay"]) or any(advance(sim, a) for a in prefix[:-1]):
            raise ValueError("Invalid history before forecast")
        origin = snapshot(sim) if config.get("tracking") else trial["delay"]
        prediction = roll(policy, level, [sim], config["cap"] - len(prefix) + 1, prefix=prefix[:-1])[0]
        if (
            prediction["outcome"] == End.WIN
            and int(prediction["actions"][0]) != prefix[-1]
            and len(prediction["actions"]) > 1
        ):
            forecast = (prefix[:-1] + decode(prediction["actions"]), origin)
        sim.load_state(original_state)
    forecast_seconds = time.process_time() - started
    try:
        if config["uniform"]:
            policy.estimates = False
        tree = search(
            policy,
            env,
            level,
            prefix,
            seed=seed_for(config["seed"], name),
            simulations=config["simulations"],
            budget=config["cap"] - len(prefix),
            stall=0,
            forecast=forecast,
        )
    finally:
        if config["uniform"]:
            policy.estimates = original
    elapsed = time.process_time() - started
    selected = tree["branches"][tree["chosen"]]
    chosen = decode(selected["actions"])
    result = roll(None, level, [env], len(chosen), prefix=prefix, overrides=[chosen], render=True)[0]
    for key in ("ram", "frames", "ending_frames", "outcome", "x"):
        if result[key] != selected[key]:
            raise ValueError(f"Rendered verification failed for {key} at {name}")
    first = tree["branches"][: len(BUTTONS)]
    q_label, risk_label = zip(*(targets(branch) for branch in first), strict=True)
    stats = {
        "start": name,
        "state": tree["state"],
        "cpu": elapsed,
        "simulations": len(tree["branches"]),
        "greedy": first[tree["base"]]["outcome"] == End.WIN,
        "alternatives": any(r["outcome"] == End.WIN for r in first),
        "clear": result["outcome"] == End.WIN,
        "controls_sha256": hashlib.sha256(bytes(BUTTONS[a] for a in prefix + chosen)).hexdigest(),
        "estimates": estimates,
        "labels": (q_label, risk_label),
    }
    if config.get("forecast"):
        stats.update(
            forecast_cpu=forecast_seconds,
            probes=sum(r.get("motion_probes", 0) for r in tree["branches"]),
            selected_plan=selected.get("proposal"),
        )
    save(file, {"config": config, "prefix": list(prefix), "metrics": stats, "tree": tree})
    return stats


def guided(
    path: Path,
    folder: Path,
    reference: Path,
    workers: int,
    seed: int,
    *,
    uniform: bool = False,
    forecast: bool = False,
    tracking: bool = False,
    simulations: int = 16,
    cap: int = SEARCH_CAP,
) -> dict:
    folder.mkdir(exist_ok=True, parents=True)
    config = {
        "checkpoint": digest(path),
        "reference": digest(reference),
        "seed": seed,
        "uniform": uniform,
        "simulations": simulations,
        "cap": cap,
    }
    if tracking:
        config["tracking"] = True
        forecast = True
    if forecast:
        config["forecast"] = True
    trials = [r for r in read(reference)["rows"] if r["changed"]]
    if not trials or len({(*r["level"], r["delay"]) for r in trials}) != len(trials):
        raise ValueError("Expected distinct paired starts")
    rows = []
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        tasks = [pool.submit(one, path, folder, config, r) for r in trials]
        for task in as_completed(tasks):
            rows.append(task.result())
            if len(rows) % 32 == 0:
                print(folder.name, len(rows), "/", len(trials), flush=True)
    rows.sort(key=lambda r: r["start"])
    if any(r["simulations"] != simulations or r["alternatives"] and not r["clear"] for r in rows):
        raise ValueError("Search budget changed or a verified clear was discarded")
    compact = [{k: v for k, v in r.items() if k not in ("labels", "estimates")} for r in rows]
    write_csv(folder / "games.csv", compact)
    summary = {
        "games": len(rows),
        "simulations": sum(r["simulations"] for r in rows),
        **{name: sum(r[name] for r in rows) for name in ("greedy", "alternatives", "clear")},
        "cpu": sum(r["cpu"] for r in rows),
        "roots_sha256": hashlib.sha256("".join(r["start"] + r["state"] for r in rows).encode()).hexdigest(),
    }
    if forecast:
        summary.update(
            forecast_cpu=sum(r["forecast_cpu"] for r in rows),
            probes=sum(r["probes"] for r in rows),
            selected_plans=sum(bool(r["selected_plan"]) for r in rows),
        )
    if tracking:
        summary["tracked_wins"] = sum(r["selected_plan"] == "tracking" and r["clear"] for r in rows)
    if rows[0]["estimates"] is not None:
        for i, name in enumerate(("finish", "death")):
            summary[name] = comparison([r["estimates"][i] for r in rows], [r["labels"][i] for r in rows])
    print(folder.name, summary, flush=True)
    save(folder / "results.json", {"config": config, "summary": summary, "rows": rows})
    return summary
