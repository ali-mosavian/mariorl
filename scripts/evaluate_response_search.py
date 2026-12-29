"""Audit a memory response followed by optional MCTS on the same changed-control snapshots."""

from __future__ import annotations

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from functools import lru_cache
from pathlib import Path

import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.mcts.recovery import snapshot
from mario_rl.mcts.response import plan_after_change
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import roll
from mario_rl.mcts.tracking import PROBE_LIMIT
from mario_rl.models.reaction import Responses
from mario_rl.models.reaction import responses
from mario_rl.training.guided_audit import SEARCH_CAP
from mario_rl.training.interventions import seed_for
from mario_rl.training.recovery_eval import checkpoint
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv


@lru_cache(maxsize=1)
def equipment(
    parent: Path, base_sha: str, trained: Path, policy_sha: str, memory: Path, memory_sha: str
) -> tuple[torch.nn.Module, torch.nn.Module, Responses]:
    spec = read(memory)
    if spec["teacher"] != base_sha or digest(memory) != memory_sha:
        raise ValueError("Wrong saved controller or parent")
    return checkpoint(parent, base_sha), checkpoint(trained, policy_sha), responses(spec)


def check(parent: Path, actor: Path, memory: Path, folder: Path, cfg: dict, row: dict, expected: dict) -> dict:
    level = tuple(row["level"])
    prefix = decode(row["actions"][: row["requested"] + 1])
    name = "%d-%d-%04d" % (*level, row["delay"])
    path = folder / (name + ".json")
    if path.exists():
        record = read(path)
        if record["config"] != cfg or record["prefix"] != list(prefix):
            raise ValueError("Stale search trial")
        return record["metrics"]
    teacher, policy, learned = equipment(parent, cfg["teacher"], actor, cfg["actor"], memory, cfg["memory"])
    env = start(level)
    if not idle(env, row["delay"], True):
        raise ValueError("Inactive prelude")
    if len(prefix) > 1:
        past = roll(None, level, [env], len(prefix) - 1, overrides=[prefix[:-1]], render=True)[0]
        if past["outcome"] != End.LIMIT:
            raise ValueError("Terminal before altered button")
    then = time.process_time()
    previous = snapshot(env)
    capture = time.process_time() - then
    prior = roll(None, level, [env], 1, overrides=[prefix[-1:]], render=True)[0]
    if prior["outcome"] != End.LIMIT:
        raise ValueError("Expected a live post-intervention state")
    started = time.process_time()
    result = plan_after_change(
        teacher,
        learned,
        policy,
        env,
        level,
        prefix,
        previous,
        seed=seed_for(cfg["seed"], name),
        budget=cfg["cap"] - len(prefix),
    )
    elapsed = time.process_time() - started + capture
    first = result["preview"]
    suffix = expected["actions"][len(prefix) : cfg["cap"]]
    comparison = expected
    if len(expected["actions"]) > cfg["cap"]:
        # A long death can outlast the search horizon. Compare RAM at the same decision.
        current = snapshot(env)
        replay = start(level)
        replay.load_state(current)
        comparison = roll(None, level, [replay], len(suffix), overrides=[decode(suffix)], render=True)[0]
        replay.load_state(current)
    if first["actions"] != suffix or first["ram"] != comparison["ram"] or first["outcome"] != comparison["outcome"]:
        raise ValueError(f"Feedback did not reproduce independent greedy play at {name}")
    chosen = result["chosen"]
    branches = result["tree"]["branches"] if result["tree"] else []
    actions = decode(chosen["actions"])
    live = roll(None, level, [env], len(actions), prefix=prefix, overrides=[actions], render=True)[0]
    for key in ("frames", "ending_frames", "ram", "outcome", "x"):
        if live[key] != chosen[key]:
            raise ValueError(f"Replay mismatch at {name} in {key}")
    stats = {
        "start": name,
        "state": result["state"],
        "cpu": elapsed,
        "simulations": result["simulations"],
        "forecasts": result["forecasts"],
        "forecast_cpu": result["forecast_cpu"],
        "probes": result["probes"],
        "tracking_probes": sum(r["motion_probes"] for r in branches if r.get("proposal") == "tracking"),
        "tracked_win": chosen.get("proposal") == "tracking" and live["outcome"] == End.WIN,
        "greedy": first["outcome"] == End.WIN,
        "clear": live["outcome"] == End.WIN,
        "controls_sha256": hashlib.sha256(bytes(BUTTONS[a] for a in prefix + actions)).hexdigest(),
    }
    save(path, {"config": cfg, "prefix": list(prefix), "metrics": stats, "search": result})
    return stats


def evaluate(
    parent: Path, actor: Path, memory: Path, reference: Path, feedback: Path, output: Path, workers: int, seed: int
) -> dict:
    torch.set_num_threads(1)
    output.mkdir(exist_ok=True, parents=True)
    spec = read(feedback)
    cfg = {
        "teacher": digest(parent),
        "actor": digest(actor),
        "memory": digest(memory),
        "reference": digest(reference),
        "feedback": digest(feedback),
        "cap": SEARCH_CAP,
        "tracking_limit": PROBE_LIMIT,
        "seed": seed,
    }
    if cfg["teacher"] != spec["config"]["checkpoint"] or cfg["memory"] != spec["config"]["memory"]:
        raise ValueError("Wrong reference for feedback")
    ref = read(reference)
    if (
        ref["config"]["schedule"] != spec["config"]["schedule"]
        or min(ref["config"]["cap"], spec["config"]["cap"]) < SEARCH_CAP
    ):
        raise ValueError("Mismatched schedule or insufficient reference length")
    if ref["config"]["checkpoint"] != cfg["teacher"] or not spec["config"]["render"] or not ref["config"]["render"]:
        raise ValueError("Need the teacher's independently rendered reference")
    cases = []
    early = 0
    for a, b in zip(ref["rows"], spec["rows"], strict=True):
        if not a["changed"]:
            continue
        n = a["requested"] + 1
        if a["level"] != b["level"] or a["delay"] != b["delay"] or a["actions"][:n] != b["actions"][:n]:
            raise ValueError("The controller history changed before the intervention")
        if n == len(a["actions"]):
            early += 1
            continue
        cases.append((a, b))
    rows = []
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        running = [pool.submit(check, parent, actor, memory, output, cfg, a, b) for a, b in cases]
        for task in as_completed(running):
            rows.append(task.result())
            if len(rows) % 24 == 0:
                print("Measured", len(rows), "/", len(cases), flush=True)
    rows.sort(key=lambda r: r["start"])
    if len({r["start"] for r in rows}) != len(cases) or any(r["greedy"] and not r["clear"] for r in rows):
        raise ValueError("Duplicate case or a rejected win")
    summary = {
        "games": len(rows),
        "immediate": early,
        "max_simulations": 16,
        "roots_sha256": hashlib.sha256("".join(r["start"] + r["state"] for r in rows).encode()).hexdigest(),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "greedy",
                "clear",
                "cpu",
                "simulations",
                "forecasts",
                "forecast_cpu",
                "probes",
                "tracking_probes",
                "tracked_win",
            )
        },
    }
    write_csv(output / "games.csv", rows)
    save(output / "results.json", {"config": cfg, "summary": summary, "rows": rows})
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "actor", "memory", "reference", "feedback", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--seed", type=int, default=291217)
    args = p.parse_args()
    print(
        evaluate(
            args.teacher, args.actor, args.memory, args.reference, args.feedback, args.output, args.workers, args.seed
        )
    )


if __name__ == "__main__":
    main()
