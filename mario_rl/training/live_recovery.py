"""Play directly from the console, planning only if a delivered command differs from the requested one."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from typing import Any

import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import position
from mario_rl.environment.level_reward import discounted_return
from mario_rl.mcts.response import plan_after_change
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import buttons
from mario_rl.mcts.rollout import decide
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import pad
from mario_rl.mcts.rollout import roll
from mario_rl.models.reaction import Responses
from mario_rl.training.interventions import Level


@torch.inference_mode()
def play_live(
    teacher: torch.nn.Module,
    learned: Responses,
    actor: torch.nn.Module,
    live: Any,
    level: Level,
    send: Callable[[int], int],
    seed: int,
    cap: int,
) -> dict:
    if cap < 1:
        raise ValueError("A live game needs at least one decision")
    prefix = b""
    frames = 0
    start_x = peak = position(live)
    origin_cpu = 0.0
    planning_cpu = 0.0
    changed_at = -1
    result = None
    for tick in range(cap):
        command = int(decide(teacher, live.ram_buffer()[None], pad(prefix)[None])[0])
        # Preserve the last state before delivery. The agent has no access to the upcoming fault.
        then = time.process_time()
        previous = live.save_state()
        origin_cpu += time.process_time() - then
        actual = send(command)
        if not 0 <= actual < len(BUTTONS):
            raise ValueError("Unknown input from controller")
        prefix += bytes([actual])
        outcome = roll(None, level, [live], 1, overrides=[prefix[-1:]], render=True)[0]
        frames += outcome["frames"]
        peak = max(peak, outcome["peak"])
        if actual != command:
            changed_at = tick
        if outcome["outcome"] != End.LIMIT or len(prefix) == cap:
            break
        if actual == command:
            continue
        then = time.process_time()
        result = plan_after_change(
            teacher, learned, actor, live, level, prefix, previous, seed=seed, budget=cap - len(prefix)
        )
        planning_cpu = time.process_time() - then
        choice = result["chosen"]
        continuation = decode(choice["actions"])
        # The single changed input has already been applied. Execute the verified suffix on the live console.
        outcome = roll(None, level, [live], len(continuation), prefix=prefix, overrides=[continuation], render=True)[0]
        for k in ("ram", "outcome", "actions", "frames", "ending_frames", "x"):
            if outcome[k] != choice[k]:
                raise RuntimeError(f"Planner diverged on the live console in {k}")
        prefix += continuation
        frames += outcome["frames"]
        peak = max(peak, outcome["peak"])
        break
    won = outcome["outcome"] == End.WIN
    return {
        **outcome,
        "level": level,
        "frames": frames,
        "peak": peak,
        "clear": won,
        "changed": changed_at != -1,
        "detected_at": changed_at,
        "actions": buttons(prefix),
        "controls_sha256": hashlib.sha256(bytes(BUTTONS[a] for a in prefix)).hexdigest(),
        "discounted_return": discounted_return(
            len(prefix), won, terminal=outcome["outcome"] in (End.WIN, End.DEATH, End.TIMEOUT), start_x=start_x
        ),
        "snapshot_cpu": origin_cpu,
        "planning_cpu": planning_cpu,
        "simulations": result["simulations"] if result else 0,
        "probes": result["probes"] if result else 0,
        "forecast": result["forecasts"] if result else 0,
        "proposal": result["chosen"].get("proposal") if result else None,
        "state": result["state"] if result else None,
    }
