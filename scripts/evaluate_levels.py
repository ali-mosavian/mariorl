"""Greedy, single-life evaluation from level starts. Reads weights only.

PYTHONPATH=build/fceumm-headless:. python scripts/evaluate_levels.py runs/policy.pt --output runs/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from functools import partial
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mario_rl.core.level_rates import LevelRates
from mario_rl.environment.fceumm import BUTTONS
from mario_rl.environment.fceumm import FRAME_SKIP
from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import confirm_finish
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import terminal
from mario_rl.environment.level_reward import discounted_return
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.level_policy import load_policy
from mario_rl.models.level_policy import policy_inputs

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mario_single_env import MarioSingleEnv

    from mario_rl.models.ram_dqn import RAMDQNNet


def count_transition(row: dict, duration: float) -> None:
    row["transition_seconds"] += duration
    row["emulator_seconds"] += duration
    row["seconds"] += duration


@torch.inference_mode()
def play_batch(
    model: RAMDQNNet,
    envs: list[MarioSingleEnv],
    level: tuple[int, int],
    delays: tuple[int, ...],
    render: bool,
) -> list[dict]:
    frames = [env.step_raw_render if render else env.step_raw for env in envs]
    count = len(envs)
    ready = np.ones(count, dtype=bool)
    waiting = np.zeros(count)
    for i, (env, delay) in enumerate(zip(envs, delays, strict=True)):
        if delay:
            before = time.perf_counter()
            ready[i] = idle(env, delay, render)
            waiting[i] = time.perf_counter() - before
    active = np.flatnonzero(ready)
    ram = [env.ram_buffer() for env in envs]
    history = np.zeros((count, HISTORY, len(BUTTONS)), dtype=np.float32)
    starts = [position(env) for env in envs]
    peaks = starts.copy()
    device = model.backbone.fc1.weight.device
    elapsed = np.zeros(count)
    emulation = np.zeros(count)
    played = [0] * count
    traces = [bytearray() for _ in envs]
    while active.size:
        started = time.perf_counter()
        past = history[active]
        inputs = policy_inputs(model, np.stack([ram[i] for i in active]), past)
        controls = torch.from_numpy(past).to(device)
        obs = torch.from_numpy(inputs).to(device)
        scores = model(obs, controls).cpu()
        actions = scores.argmax(dim=1).numpy()
        # Matrix-vector and matrix-matrix kernels can round close calls differently.
        if len(active) > 1:
            top = scores.topk(2).values
            for j in np.flatnonzero((top[:, 0] - top[:, 1]).numpy() < 1e-4):
                actions[j] = model(obs[j : j + 1], controls[j : j + 1]).argmax().item()
        history[active, :-1] = history[active, 1:]
        history[active, -1] = 0
        history[active, -1, actions] = 1
        # Apportion the shared inference cost once across the live episodes.
        elapsed[active] += (time.perf_counter() - started) / len(active)
        playing = np.ones(len(active), dtype=bool)
        for j, i in enumerate(active):
            before = time.perf_counter()
            env = envs[i]
            button = BUTTONS[actions[j]]
            traces[i].append(button)
            for _ in range(FRAME_SKIP):
                frames[i](button)
                played[i] += 1
                if terminal(env):
                    break
            emulation[i] += time.perf_counter() - before
            peaks[i] = max(peaks[i], position(env))
            playing[j] = not terminal(env) and (env.world, env.stage) == level and len(traces[i]) < 2600
            elapsed[i] += time.perf_counter() - before
        active = active[playing]

    results = []
    for i, env in enumerate(envs):
        trace = traces[i]
        row = {
            "level": level,
            "delay": delays[i],
            "decisions": len(trace),
            "idle_decisions": trace.count(0),
            "controls_sha256": hashlib.sha256(trace).hexdigest(),
            "nonidle_sha256": hashlib.sha256(trace.replace(b"\0", b"")).hexdigest(),
            "x": position(env),
            "peak": peaks[i],
            "time": env.time,
            "flag": env.flag_get,
            "mode": int(ram[i][0x770]),
            "life": env.life,
            "rendered": render,
            "frames": played[i],
            "seconds": float(elapsed[i]),
            "emulator_seconds": float(emulation[i]),
            "transition_seconds": 0.0,
        }
        count_transition(row, float(waiting[i]))
        ended = terminal(env)
        if trace:
            before = time.perf_counter()
            row["clear"], row["reason"], row["ending_frames"] = confirm_finish(env, level, render)
            count_transition(row, time.perf_counter() - before)
        else:
            row.update(clear=False, reason="ended before control", ending_frames=0)
        row["discounted_return"] = discounted_return(len(trace), row["clear"], terminal=ended, start_x=starts[i])
        results.append(row)
    return results


def evaluate(
    checkpoint: Path, level: tuple[int, int], delays: list[int], render: bool, batch_size: int, device: str = "cpu"
) -> list[dict]:
    model = load_policy(str(checkpoint), device)
    results = []
    for group in batched(delays, batch_size):
        envs = [start(level) for _ in group]
        results.extend(play_batch(model, envs, level, group, render))
    return results


def campaign(
    checkpoint: Path, render: bool, device: str = "cpu", delays: tuple[int, ...] = (0,), *, title_wait: int = 0
) -> list[dict]:
    model = load_policy(str(checkpoint), device)
    games = {delay: power_on() for delay in delays}
    results = []
    for level in LEVELS:
        entries = []
        for env in games.values():
            before = time.perf_counter()
            frames = enter_level(env, level, render, title_wait=title_wait)
            entries.append((frames, time.perf_counter() - before))
        # A campaign gets one initial delay. All later stages inherit its actual state.
        waits = tuple(games) if level == LEVELS[0] else (0,) * len(games)
        rows = play_batch(model, list(games.values()), level, waits, render)
        for delay, row, (frames, seconds) in zip(games, rows, entries, strict=True):
            count_transition(row, seconds)
            row.update(entry_frames=frames, campaign_delay=delay)
            if title_wait:
                row["title_wait"] = title_wait
        results.extend(rows)
        games = {r["campaign_delay"]: games[r["campaign_delay"]] for r in rows if r["clear"]}
        if len(delays) == 1:
            print(level, rows[0]["decisions"], rows[0]["x"], rows[0]["reason"], flush=True)
        else:
            print(f"{level[0]}-{level[1]}  {len(games)}/{len(rows)}", flush=True)
        if not games:
            break
    return results


def campaign_batches(args: argparse.Namespace) -> Iterator[list[dict]]:
    batches = list(batched(args.delays, args.batch_size))
    run = partial(campaign, args.checkpoint, args.render, args.device, title_wait=args.title_wait)
    workers = min(args.workers, len(batches))
    if workers == 1:
        yield from map(run, batches)
        return
    with worker_pool(workers, args.device) as pool:
        yield from pool.map(run, batches)


def worker_pool(workers: int, device: str) -> ProcessPoolExecutor:
    # CUDA contexts cannot be inherited by forked workers.
    context = get_context("spawn") if device == "cuda" else None
    return ProcessPoolExecutor(workers, mp_context=context, initializer=torch.set_num_threads, initargs=(1,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Policy inference device")
    parser.add_argument("--workers", type=int, help="Parallel levels or campaign batches (default 6 on CPU, 1 on CUDA)")
    parser.add_argument("--batch-size", type=int, default=32, help="Starting delays per policy call")
    parser.add_argument("--delays", type=int, nargs="+", default=[0], help="Idle NES frames before control begins")
    parser.add_argument("--title-wait", type=int, default=0, help="Extra frames before pressing Start in a campaign")
    parser.add_argument("--render", action="store_true", help="Run the full PPU on every frame")
    parser.add_argument(
        "--campaign", action="store_true", help="Play continuously from the title screen until one death"
    )
    parser.add_argument("--levels", nargs="+", help="e.g. 1-1 2-1 (default all 32)")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.workers is None:
        args.workers = 1 if args.device == "cuda" else 6
    levels = [tuple(map(int, lv.split("-"))) for lv in args.levels] if args.levels else LEVELS
    if len(set(levels)) != len(levels) or not set(levels).issubset(LEVELS):
        parser.error("Choose distinct levels from 1-1 to 8-4")
    if len(set(args.delays)) != len(args.delays) or any(d < 0 for d in args.delays):
        parser.error("Delays must be distinct and nonnegative")
    if args.title_wait < 0 or (args.title_wait and not args.campaign):
        parser.error("--title-wait requires --campaign and a nonnegative frame count")
    if args.batch_size < 1 or args.workers < 1:
        parser.error("Choose positive worker and batch counts")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    rates = LevelRates()
    totals = args.output.with_suffix(".levels.csv")
    results = []
    if args.campaign:
        if args.levels:
            parser.error("--campaign requires all levels in order")
        for rows in campaign_batches(args):
            results.extend(rows)
            for row in rows:
                rates.record(row["level"], row["clear"], sequence=row["controls_sha256"])
            rates.write(totals)
    else:
        with worker_pool(min(args.workers, len(levels)), args.device) as pool:
            tasks = [
                pool.submit(evaluate, args.checkpoint, lv, args.delays, args.render, args.batch_size, args.device)
                for lv in levels
            ]
            for task in as_completed(tasks):
                rows = task.result()
                results.extend(rows)
                level = rows[0]["level"]
                for row in rows:
                    rates.record(level, row["clear"], sequence=row["controls_sha256"])
                rates.write(totals)
                print(f"{level[0]}-{level[1]}  {rates.clears[level]}/{rates.attempts[level]}", flush=True)
        results.sort(key=lambda row: levels.index(row["level"]))
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    clears = Counter(r.get("campaign_delay", r["delay"]) for r in results if r["clear"])
    for delay in args.delays:
        print(f"delay={delay}: {clears[delay]}/{len(levels)}")
    wall = sum(r["seconds"] for r in results)
    if wall:
        emulator = sum(r["emulator_seconds"] for r in results)
        transitions = sum(r["transition_seconds"] for r in results)
        print(f"Emulator share of gameplay time {emulator / wall:.1%} ({emulator:.2f}s of {wall:.2f} worker-seconds)")
        if wall > transitions:
            print(f"During player control {(emulator - transitions) / (wall - transitions):.1%}")


if __name__ == "__main__":
    main()
