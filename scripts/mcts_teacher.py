"""Collect verified MCTS demonstrations. Planning can backtrack. Only complete live replays become labels.

PYTHONPATH=build/fceumm-headless:. python -m scripts.mcts_teacher --levels 1-1 --output runs/teacher
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.mcts import MCTSNode
from scripts.compare_mcts import Level
from scripts.compare_mcts import Snapshot
from scripts.compare_mcts import outcome
from scripts.compare_mcts import snapshot
from scripts.evaluate_levels import confirm_finish
from scripts.explore_levels import burst
from scripts.explore_levels import can_resume
from scripts.explore_levels import pipe_entrance


@dataclass
class Node(MCTSNode[Snapshot]):
    maximum: float = -math.inf
    stale: int = 0


def progress(level: Level, state: Snapshot) -> float:
    # Offline search hints only. Raw x rewards walking over the underground exit,
    # looping through a maze or skipping a pipe that leads to the next room.
    x = float(state.x)
    y = 255 - int(state.ram[0xCE])
    if level in ((1, 2), (2, 2), (4, 2), (7, 2)) and state.room == (1, 5):
        return 3600 + x - 2850
    if level in ((1, 2), (4, 2)):
        end = 2646 if level == (1, 2) else 2980
        if x > 750 and state.ram[0xB5] == 0:
            return 350
        if x > end - 140:
            return end - abs(x - end) - 0.75 * abs(y - 127)
    if level == (4, 4):
        if 330 <= x <= 1000 and y < 170:
            return x - 250
        if 1430 < x < 2070:
            if y > 140:
                return 1610 - abs(x - 1580) - 0.5 * abs(y - 180)
            if y > 100:
                return 1830 - abs(x - 1515) - abs(y - 127)
            return x + 500
        if x >= 2070:
            return x + 500
    if level == (7, 4):
        # The game counts correctly passed gates and total gates separately.
        if state.ram[0x6D9] < state.ram[0x6DA]:
            return 0
    if level == (8, 4):
        if state.room == (0, 2):
            return 3800 + x
        if x >= 4000:
            return x + 1300
        if x >= 3000:
            return 3654 - abs(x - 3654) - 0.55 * abs(y - 156)
        if x >= 1400:
            return 2490 - abs(x - 2438) - 0.9 * abs(y - 191)
        if state.ram[0x750] == 0xE5 and x < 1000:
            return 1470 - abs(x - 280) - 0.45 * abs(y - 156)
    return x


def expand(env: Any, level: Level, node: Node, rng: random.Random) -> Node:
    env.load_state(node.state.state)
    ram = env.ram_buffer()
    actions = bytearray(node.state.actions)
    first = len(actions)
    technical = level in ((4, 4), (7, 4), (8, 4)) and ram[0x74E] != 0
    length = rng.randint(2, 9) if technical else rng.randint(4, 13)
    action = repeat = 0
    for i in range(length + 72):
        if i >= length and env.player_state == 8:
            break
        if not repeat:
            action, repeat = burst(ram, rng, actions[-1] if actions else 0)
            if technical and rng.random() < 0.33:
                action = rng.choice((1, 0, 6, 6, 3, 3, 3, 2, 2, 2, 5))
                repeat = rng.randint(1, 6)
        repeat -= 1
        button = action
        if level == (8, 4) and pipe_entrance(env, ram) and rng.random() < 0.9:
            button = 7
        if env.player_state != 8:
            button = 0
        actions.append(button)
        if advance(env, button) or (env.world, env.stage) != level:
            break
    done, won = outcome(env, level)
    state = snapshot(env, bytes(actions), done=done, won=won)
    child = Node(state, state.ram, parent=node, action=actions[first], terminal=done)
    node.children.append(child)
    return child


def select(node: Node) -> Node:
    while node.children:
        width = min(48, 2 + int(math.log2(node.visits)) + int(math.sqrt(node.stale) / 4))
        active = [child for child in node.children if not child.terminal]
        if len(node.children) < width or not active:
            break
        node = max(active, key=lambda c: 0.8 * c.maximum + 0.2 * c.ucb_score(5.5) - 0.33 * math.log1p(c.stale))
    return node


def backup(node: Node, score: float) -> None:
    while node is not None:
        if score > node.maximum:
            node.maximum = score
            node.stale = 0
        else:
            node.stale += 1
        node.visits += 1
        node.total_value += score
        node = node.parent


def search(env: Any, level: Level, anchor: Snapshot, seed: int, budget: int, scale: float) -> tuple[Snapshot, int]:
    rng = random.Random(seed)
    root = Node(anchor, anchor.ram)
    best = anchor
    peak = progress(level, anchor)
    for _ in range(budget):
        node = select(root)
        for _ in range(2):
            node = expand(env, level, node, rng)
            if node.terminal:
                break
            score = progress(level, node.state)
            if score > peak and can_resume(env):
                peak = score
                best = node.state
        if node.state.won:
            backup(node, 600.0)
            return node.state, root.visits
        value = progress(level, node.parent.state) / scale - 0.85 if node.terminal else score / scale
        backup(node, value)
    return best, root.visits


def plan(level: Level, initial: Snapshot, prior: bytes, seed: int, budget: int) -> tuple[bytes, int]:
    env = start(level, initial.state)
    prefix = bytearray()
    anchors = [initial]
    for action in prior:
        prefix.append(action)
        if advance(env, action) or (env.world, env.stage) != level:
            if outcome(env, level)[1]:
                return bytes(prefix), 0
            break
        if can_resume(env) and len(prefix) % 8 == 0:
            anchors.append(snapshot(env, bytes(prefix)))
    simulations = 0
    best_length = -1
    best_progress = -math.inf
    attempt = 0
    if prior:
        anchors = [s for s in anchors if not s.actions or len(s.actions) + 22 < len(prefix)]
    while simulations < budget:
        anchor = anchors[-1]
        scale = (36, 76, 24)[attempt % 3]
        best, used = search(env, level, anchor, seed + attempt * 701, min(900, budget - simulations), scale)
        simulations += used
        if best.won:
            return best.actions, simulations
        score = progress(level, best)
        if (
            score > best_progress
            and len(best.actions) >= best_length + 4
            and len(best.actions) > len(anchor.actions) + 20
        ):
            best_length = len(best.actions)
            best_progress = score
            env.load_state(anchor.state)
            for i, action in enumerate(best.actions[len(anchor.actions) : -15], len(anchor.actions) + 1):
                advance(env, action)
                if i % 10 == 0 and can_resume(env):
                    anchors.append(snapshot(env, best.actions[:i]))
        elif len(anchors) > 1:
            anchors = anchors[: max(1, len(anchors) - 2 - attempt % 4)]
        attempt += 1
    return b"", simulations


def collect(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    env = power_on() if args.campaign else None
    levels = [tuple(map(int, name.split("-"))) for name in args.levels] if args.levels else LEVELS
    if args.campaign and tuple(levels) != LEVELS:
        raise ValueError("A full game requires all 32 stages in order")
    for level in levels:
        name = "%d-%d" % level
        steps = 0
        if args.campaign:
            enter_level(env, level, render=True, title_wait=args.title_wait)
        else:
            env = start(level)
        delay = args.delay if level == LEVELS[0] or not args.campaign else 0
        if not idle(env, delay, True):
            raise ValueError(f"{name} died during the start delay")
        path = args.output / f"{name}.json"
        before = snapshot(env, b"")
        origin = hashlib.sha256(before.ram).hexdigest()
        if path.exists():
            record = json.loads(path.read_text())
            if (
                record["initial"],
                record["delay"],
                bool(record.get("campaign")),
                record.get("campaign_delay", 0),
                record.get("title_wait", 0),
            ) != (origin, delay, args.campaign, args.delay if args.campaign else 0, args.title_wait):
                raise ValueError(f"{path} belongs to a different start")
            actions = bytes(record["actions"])
        else:
            source = args.prior / path.name if args.prior else None
            hint = bytes(json.loads(source.read_text())["actions"]) if source and source.is_file() else b""
            seed = args.seed + LEVELS.index(level)
            actions, steps = plan(level, before, hint, seed, args.simulations)
            if not actions:
                raise RuntimeError(f"No solution for {name} in {steps} simulations")
            record = {
                "level": level,
                "delay": delay,
                "actions": list(actions),
                "seed": seed,
                "simulations": steps,
                "initial": origin,
            }
            if args.campaign:
                record.update(campaign=True, campaign_delay=args.delay, title_wait=args.title_wait)
        used = 0
        for action in actions:
            used += 1
            for _ in range(FRAME_SKIP):
                env.step_raw_render(BUTTONS[action])
                if terminal(env):
                    break
            if terminal(env):
                break
        clear, reason, _ = confirm_finish(env, level, True)
        if not clear or used != len(actions):
            raise RuntimeError(f"{name} failed fresh replay at {used}: {reason}")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record) + "\n")
            tmp.replace(path)
        print(name, used, steps, reason, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--campaign", action="store_true")
    parser.add_argument("--levels", nargs="+")
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument("--title-wait", type=int, default=0)
    parser.add_argument("--simulations", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.delay < 0 or args.title_wait < 0 or args.simulations <= 0 or (args.title_wait and not args.campaign):
        parser.error("Use nonnegative delays, positive simulations and --campaign for title waits")
    collect(args)


if __name__ == "__main__":
    main()
