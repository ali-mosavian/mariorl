"""Batched policy rollouts from live starts or independent copies of one search root."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any

import numpy as np
import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import confirm_finish
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.environment.level_reward import discounted_return
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.level_policy import policy_inputs
from mario_rl.models.reaction import Memory
from mario_rl.models.reaction import Movement
from mario_rl.models.reaction import Responses
from mario_rl.training.interventions import Level
from mario_rl.training.interventions import Trial


class End(StrEnum):
    WIN = "win"
    DEATH = "death"
    STALL = "stall"
    LIMIT = "cutoff"
    TIMEOUT = "timeout"
    EARLY = "before control"
    INVALID = "unconfirmed transition"


def buttons(actions: bytes) -> str:
    return "".join(map(str, actions))


def decode(trace: str) -> bytes:
    return bytes(map(int, trace))


def pad(prefix: bytes) -> np.ndarray:
    history = np.zeros((HISTORY, len(BUTTONS)), dtype=np.float32)
    previous = np.frombuffer(prefix[-HISTORY:], np.uint8)
    history[np.arange(HISTORY - len(previous), HISTORY), previous] = 1
    return history


def end_state(env: Any, level: Level, render: bool) -> tuple[End, int]:
    if (env.world, env.stage) != level:
        return End.INVALID, 0
    frames = 0
    time_left = env.time
    if env.flag_get:
        won, _, frames = confirm_finish(env, level, render)
        if won:
            return End.WIN, frames
    if env.is_dead or env.is_dying:
        return (End.DEATH if time_left else End.TIMEOUT), frames
    return End.INVALID, frames


@torch.inference_mode()
def decide(model: Any, rams: np.ndarray, history: np.ndarray) -> np.ndarray:
    x = torch.from_numpy(policy_inputs(model, rams, history))
    h = torch.from_numpy(history)
    logits = model(x, h)
    actions = logits.argmax(1).numpy()
    if len(rams) > 1:
        scores = logits.topk(2).values
        for i in np.flatnonzero((scores[:, 0] - scores[:, 1]).numpy() < 0.0001):
            actions[i] = model(x[i : i + 1], h[i : i + 1]).argmax().item()
    return actions


def respond(
    model: Any, agents: list[Memory], lanes: list[int], rams: list[np.ndarray], history: np.ndarray
) -> np.ndarray:
    views = []
    for i in lanes:
        last = history[i, -1]
        views.append(agents[i].observe(rams[i], int(last.argmax()) if last.any() else -1))
    choices = decide(model, np.stack(views), np.stack([agents[i].commands for i in lanes]))
    return np.array([agents[i].issue(int(a)) for i, a in zip(lanes, choices, strict=True)])


def roll(
    model: Any,
    level: Level,
    envs: list[Any],
    budget: int,
    *,
    prefix: bytes = b"",
    overrides: list[bytes] | None = None,
    trials: list[Trial] | None = None,
    render: bool = False,
    stall: int = 0,
    responses: Responses | None = None,
    saved_memory: Memory | None = None,
    movement: Movement | None = None,
    before_trial: dict[int, np.ndarray] | None = None,
) -> list[dict]:
    # Overrides are tree edges from an identical prefix. A trial perturbs a live trajectory once.
    n = len(envs)
    if n == 0 or budget < 1 or (trials is not None and overrides is not None):
        raise ValueError("Invalid rollout")
    if trials is not None and (len(trials) != n or any(job.level != level for job in trials)):
        raise ValueError("Trial batch mixes levels")
    if overrides is not None and (len(overrides) != n or any(len(a) > budget for a in overrides)):
        raise ValueError("Invalid root decisions")
    feedback = responses is not None or movement is not None
    if feedback and (overrides is not None or prefix):
        raise ValueError("Controller memory must follow a whole life")
    agents = [Memory(responses or {}, movement=movement) for _ in envs] if feedback else None
    if saved_memory is not None:
        if n != 1 or not prefix or overrides is not None or trials is not None or agents is not None:
            raise ValueError("Expected one uninterrupted feedback continuation")
        agents = [saved_memory]
    if any((e.world, e.stage) != level or terminal(e) for e in envs):
        raise ValueError("Rollouts must start from a live state")
    endings = [End.LIMIT] * n
    finish = [0] * n
    commands = [bytearray() for _ in envs]
    rams = [e.ram_buffer() for e in envs]
    steps = [e.step_raw_render if render else e.step_raw for e in envs]
    first = [position(e) for e in envs]
    last = first.copy()
    peak = first.copy()
    frames = [0] * n
    updated = [0] * n
    history = np.repeat(pad(prefix)[None], n, axis=0)
    intended = [-1] * n
    digests = [""] * n
    active = list(range(n))
    if trials is not None:
        for i, job in enumerate(trials):
            if not idle(envs[i], job.delay, render):
                active.remove(i)
                endings[i] = End.EARLY
            first[i] = peak[i] = last[i] = position(envs[i])

    for t in range(budget):
        if not active:
            break
        select = [i for i in active if overrides is None or t >= len(overrides[i])]
        choices = {}
        if select:
            if agents is None:
                actions = decide(model, np.stack([rams[i] for i in select]), history[select])
            else:
                actions = respond(model, agents, select, rams, history)
            choices = dict(zip(select, map(int, actions), strict=True))
        live = []
        for i in active:
            action = choices[i] if i in choices else overrides[i][t]
            if trials is not None and t == trials[i].at:
                if before_trial is not None:
                    before_trial[i] = envs[i].save_state()
                intended[i] = action
                action = trials[i].execute(action)
            commands[i].append(action)
            env = envs[i]
            history[i, :-1] = history[i, 1:]
            history[i, -1] = 0
            history[i, -1, action] = 1
            for _ in range(FRAME_SKIP):
                steps[i](BUTTONS[action])
                frames[i] += 1
                if terminal(env):
                    break
            last[i] = position(env)
            if last[i] > peak[i]:
                peak[i] = last[i]
                updated[i] = t + 1
            if terminal(env) or (env.world, env.stage) != level:
                digests[i] = hashlib.sha256(rams[i]).hexdigest()
                endings[i], finish[i] = end_state(env, level, render)
            elif stall and t + 1 - updated[i] >= stall:
                endings[i] = End.STALL
            else:
                live.append(i)
        active = live
    results = []
    for i, trace in enumerate(commands):
        end = endings[i]
        win = end == End.WIN
        meta = {
            "actions": buttons(trace),
            "outcome": end,
            "frames": frames[i],
            "ending_frames": finish[i],
            "x": last[i],
            "peak": peak[i],
            "ram": digests[i] or hashlib.sha256(rams[i]).hexdigest(),
        }
        if agents is not None:
            meta.update(mismatches=agents[i].mismatches, responses=agents[i].repairs)
        if trials is not None:
            task = trials[i]
            reached = intended[i] >= 0
            applied = trace[task.at] if reached else -1
            meta.update(
                level=level,
                delay=task.delay,
                requested=task.at,
                intended=intended[i],
                forced=applied,
                changed=reached and intended[i] != applied,
                clear=win,
                rendered=render,
                controls_sha256=hashlib.sha256(bytes(BUTTONS[a] for a in trace)).hexdigest(),
                discounted_return=discounted_return(
                    len(trace), win, terminal=end in (End.WIN, End.DEATH, End.TIMEOUT), start_x=first[i]
                ),
            )
        results.append(meta)
    return results


def play_trials(
    model: Any,
    trials: list[Trial],
    *,
    render: bool,
    cap: int = 2600,
    responses: Responses | None = None,
    movement: Movement | None = None,
) -> list[dict]:
    if not trials:
        return []
    return roll(
        model,
        trials[0].level,
        [start(job.level) for job in trials],
        cap,
        trials=trials,
        render=render,
        responses=responses,
        movement=movement,
    )
