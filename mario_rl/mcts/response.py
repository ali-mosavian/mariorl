"""Confirm a remembered correction first, then spend unused simulations on MCTS."""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
import torch

from mario_rl.environment.fceumm import start
from mario_rl.mcts.recovery import Forecast
from mario_rl.mcts.recovery import search
from mario_rl.mcts.recovery import snapshot
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decide
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import pad
from mario_rl.mcts.rollout import roll
from mario_rl.models.reaction import Memory
from mario_rl.models.reaction import Responses
from mario_rl.training.interventions import Level


@torch.inference_mode()
def plan_after_change(
    teacher: Any,
    proposals: Responses,
    actor: Any,
    live: Any,
    level: Level,
    prefix: bytes,
    previous: np.ndarray,
    *,
    seed: int,
    budget: int,
    simulations: int = 16,
) -> dict:
    # The first mismatch is observable from the last command and the controller feedback.
    if not prefix or simulations < 14 or budget < 1:
        raise ValueError("A live post-input snapshot and at least 14 simulations are required")
    current = snapshot(live)
    past = prefix[:-1]
    memory = Memory(proposals, commands=pad(past), sent=past[-1] if past else -1, waiting=not any(past))
    sim = start(level)
    sim.load_state(previous)
    obs = memory.observe(sim.ram_buffer(), memory.sent)
    desired = int(decide(teacher, obs[None], memory.commands[None])[0])
    memory.issue(desired)
    if desired == prefix[-1]:
        raise ValueError("The controller did not deviate from the requested action")
    sim.load_state(current)
    preview = roll(teacher, level, [sim], budget, prefix=prefix, saved_memory=memory)[0]
    sim.load_state(current)
    forecasts = 0
    forecast_cpu = 0.0

    def predict() -> Forecast | None:
        nonlocal forecasts, forecast_cpu
        forecasts += 1
        started = time.process_time()
        sim.load_state(previous)
        plan = roll(actor, level, [sim], budget + 1, prefix=past)[0]
        forecast_cpu = time.process_time() - started
        if plan["outcome"] != End.WIN or len(plan["actions"]) <= 1 or int(plan["actions"][0]) == prefix[-1]:
            return None
        return past + decode(plan["actions"]), previous

    tree = None
    chosen = preview
    visits = 0
    probes = 0
    if preview["outcome"] != End.WIN:
        # Count both the initial rollout and the optional forecast against the cap.
        tree = search(
            actor,
            live,
            level,
            prefix,
            seed=seed,
            simulations=simulations - 2,
            budget=budget,
            stall=0,
            forecast=predict,
            stop_on_win=True,
        )
        chosen = tree["branches"][tree["chosen"]]
        visits = len(tree["branches"])
        probes = sum(r.get("motion_probes", 0) for r in tree["branches"])
    if forecasts > 1 or 1 + forecasts + visits > simulations or not np.array_equal(snapshot(live), current):
        raise RuntimeError("Search exceeded its budget or changed the live NES")
    return {
        "state": hashlib.sha256(current).hexdigest(),
        "preview": preview,
        "tree": tree,
        "chosen": chosen,
        "simulations": 1 + forecasts + visits,
        "forecasts": forecasts,
        "forecast_cpu": forecast_cpu,
        "probes": probes,
    }
