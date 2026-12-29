"""Emulator PUCT with a matched policy continuation for every first control."""

from __future__ import annotations

import base64
import hashlib
import math
import random
import zlib
from collections.abc import Callable
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.mcts.forecast import proposals
from mario_rl.mcts.node import MCTSNode
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import buttons
from mario_rl.mcts.rollout import pad
from mario_rl.mcts.rollout import roll
from mario_rl.mcts.tracking import track
from mario_rl.models.level_policy import policy_inputs
from mario_rl.training.interventions import Level

N = len(BUTTONS)
type Node = MCTSNode[bytes]
type Forecast = tuple[bytes, int | np.ndarray]


def snapshot(env: Any) -> np.ndarray:
    state = env.save_state()
    # BuildSFCPU uses strcpy into uninitialized four-byte tags. CheckS stops at
    # the first NUL. Zero only the tag padding, keeping every payload byte.
    if state[:4].tobytes() != b"FCS\xff" or state[16] != 1:
        raise ValueError("Unexpected FCEUmm snapshot format")
    offset = 21
    end = offset + int.from_bytes(state[17:21], "little")
    while offset < end:
        tag = state[offset : offset + 4]
        if (zero := tag.tobytes().find(b"\0")) >= 0:
            tag[zero + 1 :] = 0
        offset += 8 + int.from_bytes(state[offset + 4 : offset + 8], "little")
    if offset != end:
        raise ValueError("Truncated CPU state")
    return state


@torch.inference_mode()
def prior(policy: Any, ram: np.ndarray, prefix: bytes) -> tuple[int, list[float]]:
    h = pad(prefix)[None]
    x = torch.from_numpy(policy_inputs(policy, ram[None], h))
    past = torch.from_numpy(h)
    if getattr(policy, "estimates", False):
        scores, value, risk = policy.analyze(x, past)
        preference = torch.softmax(2 * (value - risk), dim=1)[0].numpy()
    else:
        scores = policy(x, past)
        preference = np.full(N, 1 / N)
    best = int(scores.argmax(1).item())
    probs = 0.15 / N + 0.55 * preference
    probs[best] += 0.30
    return best, probs.tolist()


def reward(row: dict, initial_x: int) -> float:
    if row["outcome"] == End.WIN:
        return 1.0
    progress = math.tanh(max(0, row["peak"] - initial_x) / 800)
    return 0.30 * progress + 0.10 * min(1.0, len(row["actions"]) / 240.0) - 0.25


def backup(node: Node, score: float) -> None:
    while node is not None:
        node.visits += 1
        node.total_value += score
        node = node.parent


def extend(
    root: Node, state: np.ndarray, env: Any, policy: Any, prefix: bytes, rng: random.Random, budget: int
) -> Node:
    node = root
    while node.children:
        expandable = [child for child in node.children if not child.terminal and child.visits]
        if not expandable and not all(c.terminal for c in node.children):
            return root
        if node is not root and len(node.children) < N and not expandable:
            break
        if not expandable:
            node.terminal = True
            return node
        if node is not root and len(node.children) < min(N, math.ceil(math.sqrt(node.visits))):
            break
        node = max(expandable, key=lambda c: c.puct_score(1.8))
    env.load_state(state)
    for act in node.state:
        if advance(env, act):
            node.terminal = True
            return node
    if len(node.state) >= budget:
        node.terminal = True
        return node
    best, ps = prior(policy, env.ram_buffer(), prefix + node.state)
    options = node.get_untried_actions(N)
    # Explore longer button holds as the tree grows. The eight root edges always last exactly one decision.
    if not node.children and node.action in options:
        a = node.action
        repeat = rng.choice((2, 4, 8))
    else:
        a = rng.choices(options, weights=[ps[i] for i in options])[0]
        repeat = 1 if a == best else rng.choice((1, 2, 4))
    path = node.state + bytes([a]) * min(repeat, budget - len(node.state))
    child = MCTSNode(state=path, obs=None, parent=node, action=a, prior=ps[a])
    node.children.append(child)
    return child


def corrections(level: Level, state: np.ndarray, prefix: bytes, forecast: Forecast) -> Iterator[tuple[str, bytes, int]]:
    plan, origin = forecast
    yield from proposals(level, state, prefix, plan, origin)
    if isinstance(origin, np.ndarray) and any(plan[: len(prefix)]):
        sequence, probes = track(level, origin, state, plan[len(prefix) - 1 :])
        if sequence:
            yield "tracking", sequence, probes


def search(
    policy: Any,
    live: Any,
    level: Level,
    prefix: bytes,
    *,
    simulations: int,
    budget: int,
    seed: int,
    stall: int = 200,
    forecast: Forecast | Callable[[], Forecast | None] | None = None,
    stop_on_win: bool = False,
) -> dict:
    if simulations <= N or budget < 1 or terminal(live):
        raise ValueError(f"Need a live start and more than {N} simulations")
    ram = live.ram_buffer().copy()
    state = snapshot(live)
    rng = random.Random(seed)
    initial_x = position(live)
    base, ps = prior(policy, ram, prefix)
    root = MCTSNode(state=b"", obs=ram)
    root.children = [MCTSNode(state=bytes([a]), obs=None, parent=root, action=a, prior=ps[a]) for a in range(N)]
    lanes = [start(level) for _ in range(N)]
    records = []

    def simulate(leaves: list[Node]) -> None:
        envs = lanes[: len(leaves)]
        for env in envs:
            env.load_state(state)
            if not np.array_equal(env.ram_buffer(), ram):
                raise RuntimeError("Branch failed to restore its root")
        rows = roll(policy, level, envs, budget, prefix=prefix, overrides=[leaf.state for leaf in leaves], stall=stall)
        for node, row in zip(leaves, rows, strict=True):
            if len(row["actions"]) <= len(node.state):
                node.terminal = True
            backup(node, reward(row, initial_x))
            records.append({**row, "edge": buttons(node.state)})

    # These are the only samples used to compare first-action outcomes. Later PUCT visits are adaptive.
    simulate(root.children)
    if forecast is not None and simulations >= N + 4 and not any(r["outcome"] == End.WIN for r in records):
        plan = forecast() if callable(forecast) else forecast
        suggestions = corrections(level, state, prefix, plan) if plan is not None else ()
        for kind, sequence, probes in suggestions:
            edge = sequence[:budget]
            lanes[0].load_state(state)
            row = roll(policy, level, lanes[:1], budget, prefix=prefix, overrides=[edge])[0]
            backup(root.children[edge[0]], reward(row, initial_x))
            records.append({**row, "edge": buttons(edge), "proposal": kind, "motion_probes": probes})
            if row["outcome"] == End.WIN:
                break
    while len(records) < simulations:
        if stop_on_win and any(r["outcome"] == End.WIN for r in records):
            break
        wave = []
        for _ in range(min(4, simulations - len(records))):
            leaf = extend(root, state, lanes[0], policy, prefix, rng, budget)
            if leaf is root:
                break
            # A terminal leaf costs a simulation too. Keep its known return without double-labelling it.
            if leaf.terminal:
                previous = next(row for row in records if row["edge"] == buttons(leaf.state))
                backup(leaf, reward(previous, initial_x))
                records.append(previous.copy())
            else:
                wave.append(leaf)
                # Virtual loss spreads simultaneous rollouts across the tree.
                backup(leaf.parent, -1.0)
        if not wave and root.terminal:
            while len(records) < simulations:
                node = max(root.children, key=lambda c: c.puct_score(1.8))
                previous = records[node.action]
                backup(node, reward(previous, initial_x))
                records.append(previous.copy())
            break
        if wave:
            for leaf in wave:
                parent = leaf.parent
                while parent is not None:
                    parent.visits -= 1
                    parent.total_value += 1.0
                    parent = parent.parent
            simulate(wave)

    visits = [child.visits for child in root.children]
    winners = [i for i, r in enumerate(records) if r["outcome"] == End.WIN]
    required = len(records) if stop_on_win and winners else simulations
    if not (root.visits == sum(visits) == len(records) == required <= simulations):
        raise RuntimeError("Incomplete tree")
    selected = base
    if winners and base not in winners:
        selected = min(
            winners,
            key=lambda i: (len(records[i]["edge"]), -visits[int(records[i]["actions"][0])], len(records[i]["actions"])),
        )
    # FCEUmm serializes two process-wide audio filter accumulators (FAC1/FAC2).
    # Restore them on a spare lane, without ever rewinding the live game.
    lanes[0].load_state(state)
    if not np.array_equal(state, snapshot(live)):
        raise RuntimeError("Search changed the live NES")
    return {
        "at": len(prefix),
        "ram": hashlib.sha256(ram).hexdigest(),
        "state": hashlib.sha256(state).hexdigest(),
        "snapshot": base64.b64encode(zlib.compress(state)).decode("ascii"),
        "base": base,
        "budget": budget,
        "seed": seed,
        "priors": ps,
        "visits": visits,
        "chosen": selected,
        "branches": records,
    }
