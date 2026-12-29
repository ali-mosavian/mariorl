"""Fit a shared dueling Q-network to successful episodes collected by explore_levels.py.

PYTHONPATH=build/fceumm-headless:. python scripts/train_self_imitation.py runs/explore --output runs/policy.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from concurrent.futures import Future
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import numpy as np
import torch
from torch.nn import functional as F

from mario_rl.core.config import LEVEL_DISCOUNT
from mario_rl.core.reward_plot import RETURN_LABEL
from mario_rl.core.reward_plot import RewardPlot
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import LEVELS
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import probe_finish
from mario_rl.environment.fceumm import start
from mario_rl.environment.level_reward import FINISH_REWARD
from mario_rl.environment.level_reward import level_reward
from mario_rl.models.level_policy import COUNTDOWN_SIZE
from mario_rl.models.level_policy import SIZE
from mario_rl.models.level_policy import histories
from mario_rl.models.level_policy import load_policy
from mario_rl.models.level_policy import network
from mario_rl.models.level_policy import observe
from mario_rl.training.mcts_targets import compatible_episodes
from mario_rl.training.mcts_targets import search_targets
from scripts.evaluate_levels import play_batch

if TYPE_CHECKING:
    from mario_single_env import MarioSingleEnv
    from mario_rl.models.ram_dqn import RAMDQNNet


def episode(record: dict, env: MarioSingleEnv | None = None) -> tuple[np.ndarray, ...]:
    level = tuple(record["level"])
    if env is None:
        env = start(level)
    else:
        enter_level(env, level, title_wait=record.get("title_wait", 0))
    if not idle(env, record["delay"]):
        raise ValueError(f"{level} ended before control at delay {record['delay']}")
    actions = np.asarray(record["actions"], dtype=np.int64)
    ram = env.ram_buffer()
    states = np.empty((len(actions), len(ram)), dtype=np.uint8)
    returns = np.empty(len(actions), dtype=np.float32)
    for i, action in enumerate(actions):
        states[i] = ram
        x = position(env)
        done = advance(env, int(action))
        if (
            done != (i == len(actions) - 1)
            or (env.world, env.stage) != level
            or (done and not probe_finish(env, level)[0])
        ):
            raise ValueError(f"{level} failed to reproduce at decision {i + 1}")
        returns[i] = level_reward(x, position(env), done, env.flag_get) / FINISH_REWARD
    for i in range(len(actions) - 2, -1, -1):
        returns[i] += LEVEL_DISCOUNT * returns[i + 1]
    past = histories(actions)
    return observe(states, COUNTDOWN_SIZE, history=past), past, actions, returns


def cache_directory(root: Path) -> Path:
    import mario_single_env
    from gym_super_mario_bros.roms import rom_path

    from mario_rl.environment import fceumm
    from mario_rl.environment import level_reward as rewards
    from mario_rl.models import level_policy

    fingerprint = hashlib.sha256(bytes(fceumm.BUTTONS))
    fingerprint.update(str(LEVEL_DISCOUNT).encode())
    for file in (
        __file__,
        fceumm.__file__,
        rewards.__file__,
        level_policy.__file__,
        mario_single_env.__file__,
        rom_path(False, "vanilla"),
    ):
        fingerprint.update(hashlib.sha256(Path(file).read_bytes()).digest())
    folder = root / fingerprint.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def cached_episode(record: dict, root: Path) -> tuple[np.ndarray, ...]:
    actions = np.asarray(record["actions"], dtype=np.int64)
    key = hashlib.sha256(actions.tobytes()).hexdigest()
    world, stage = record["level"]
    path = root / f"{world}-{stage}-{record['delay']}-{key}.npz"
    try:
        with np.load(path, allow_pickle=False) as verified:
            return verified["states"], histories(actions), actions, verified["returns"]
    except (FileNotFoundError, BadZipFile, ValueError, KeyError):
        pass
    result = episode(record)
    with NamedTemporaryFile(dir=root, delete=False) as stream:
        np.savez_compressed(stream, states=result[0], returns=result[3])
    Path(stream.name).replace(path)
    return result


def replay_game(records: list[dict]) -> list[tuple[np.ndarray, ...]]:
    # Each game inherits its own state through all 32 stages. Never reuse independent level starts.
    env = power_on()
    return [episode(record, env) for record in records]


def samples(
    paths: list[Path],
    device: str,
    workers: int = 1,
    campaign: bool = False,
    cache: Path | None = None,
    *,
    countdown: bool = False,
) -> tuple[torch.Tensor, ...]:
    candidates = {}
    continuous = {}
    for folder in paths:
        for path in sorted(folder.glob("*-*.json")):
            record = json.loads(path.read_text())
            if record.get("clear") is False:
                continue
            if not (actions := record["actions"]):
                continue
            if record.get("campaign"):
                key = tuple(record["level"])
                initial = record.get("campaign_delay", 0)
                game = continuous.setdefault((record.get("title_wait", 0), initial), {})
                expected_delay = initial if key == LEVELS[0] else 0
                if not campaign or initial < 0 or key in game or record["delay"] != expected_delay:
                    raise ValueError(f"Use --campaign with one uninterrupted game per opening, got {path}")
                game[key] = record
                continue
            lengths = record.get("lengths") or {record["delay"]: len(actions)}
            for delay, length in lengths.items():
                key = (*record["level"], int(delay))
                trace = actions[:length]
                candidates.setdefault(key, {})[bytes(trace)] = record | {"delay": int(delay), "actions": trace}
    if not candidates and not continuous:
        raise ValueError("No successful episodes found")
    if campaign and (not continuous or any(tuple(sorted(game)) != LEVELS for game in continuous.values())):
        raise ValueError("A campaign requires one episode for each level in order")
    games = [[continuous[d][level] for level in LEVELS] for d in sorted(continuous)]
    records = [candidates[key][trace] for key in sorted(candidates) for trace in sorted(candidates[key], key=len)]
    load = episode if cache is None else partial(cached_episode, root=cache_directory(cache))
    if workers == 1 or len(records) + len(games) == 1:
        episodes = list(map(load, records))
        for game in games:
            episodes.extend(replay_game(game))
    else:
        with ProcessPoolExecutor(workers) as pool:
            episodes = list(pool.map(load, records))
            for game in pool.map(replay_game, games):
                episodes.extend(game)
    if records:
        size = COUNTDOWN_SIZE if countdown else SIZE
        segments = episodes[len(records) :]
        games_by_level = {level: segments[i :: len(LEVELS)] for i, level in enumerate(LEVELS)} if games else {}
        individual = compatible_episodes(records, episodes[: len(records)], size, load, games_by_level)
        episodes = individual + segments
    levels = set(LEVELS) if campaign else {tuple(record["level"]) for record in records}
    print(f"Verified {len(episodes)} clears from {len(levels)} levels", flush=True)
    states, *other = (torch.as_tensor(np.concatenate(a), device=device) for a in zip(*episodes, strict=True))
    return (states if countdown else states[:, :SIZE], *other)


def loss(q: torch.Tensor, actions: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    # Monte Carlo Q targets plus a large-margin loss on self-generated successes.
    chosen = q.gather(1, actions[:, None]).squeeze(1)
    margin = (q + 0.25).scatter(1, actions[:, None], chosen[:, None]).amax(dim=1) - chosen
    return F.smooth_l1_loss(chosen, returns, beta=0.1) + 4 * margin.square().mean()


def probe_rewards(
    policy: RAMDQNNet, levels: list[tuple[int, int]], delays: list[int], epoch: int, plot: RewardPlot
) -> None:
    rows = []
    for level in levels:
        for batch in batched(delays, 32):
            rows.extend(play_batch(policy, [start(level) for _ in batch], level, batch, False))
    with plot.path.with_suffix(".jsonl").open("a" if epoch else "w") as stream:
        for row in rows:
            stream.write(json.dumps({"epoch": epoch, **row}) + "\n")
    plot.record([(r["discounted_return"], r["clear"]) for r in rows], step=epoch)
    point = plot.points[-1]
    mean = f"{point.mean:.3f}" if point.mean is not None else "unscored"
    print(
        f"epoch={epoch} greedy_return={mean} scored={point.scored} clears={point.clears}/{point.attempts}", flush=True
    )


def train(probes: ThreadPoolExecutor) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Update this policy in place in memory and save to a new path")
    parser.add_argument("--self-play", type=Path, nargs="+", help="Completed games collected using --init")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1, help="CPU processes for verifying trajectories")
    parser.add_argument("--reward-every", type=int, default=25, help="Epochs between greedy rollouts (0 disables them)")
    parser.add_argument("--reward-levels", nargs="+", default=["1-1", "2-2", "4-4", "8-4"], help="Fixed greedy probes")
    parser.add_argument("--reward-delays", type=int, nargs="+", default=[0], help="Initial idle frames per probe level")
    parser.add_argument("--cache", type=Path, help="Reuse verified independent episodes on subsequent fits")
    parser.add_argument("--campaign", action="store_true", help="Verify a complete game from power-on")
    parser.add_argument(
        "--countdown", action="store_true", help="Read the visible timer while waiting with no recent movement controls"
    )
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    names = {"%d-%d" % level: level for level in LEVELS}
    if (
        args.reward_every < 0
        or len(set(args.reward_levels)) != len(args.reward_levels)
        or not set(args.reward_levels) <= names.keys()
    ):
        parser.error("Use a nonnegative reward interval and distinct levels from 1-1 to 8-4")
    if min(args.reward_delays) < 0 or len(set(args.reward_delays)) != len(args.reward_delays):
        parser.error("Use distinct nonnegative delays for the reward probes")
    if args.self_play and not args.init:
        parser.error("--self-play requires the checkpoint used to play the games in --init")
    if args.init and args.output.resolve() == args.init.resolve():
        parser.error("Use a separate output so the policy that generated the games stays available")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()
    extra = {}
    initial = None
    visits = None
    if args.init:
        initial = load_policy(str(args.init), args.device).train()
        args.width = initial.backbone.feature_dim
        args.countdown = initial.backbone.fc1.in_features == COUNTDOWN_SIZE
        extra["parent_sha256"] = hashlib.sha256(args.init.read_bytes()).hexdigest()
    if args.countdown:
        extra["timer_from_first_idle"] = True
    if args.self_play:
        args.data.extend(path / "episodes" for path in args.self_play)
        visits = search_targets(
            args.self_play, extra["parent_sha256"], args.workers, args.device, initial.backbone.fc1.in_features
        )
        extra["search_roots"] = len(visits[0])
    states, histories_, actions, returns = samples(
        args.data, args.device, args.workers, args.campaign, args.cache, countdown=args.countdown
    )
    loaded = time.perf_counter()
    print(f"Prepared data in {loaded - started:.2f}s", flush=True)
    model = initial if initial is not None else network(args.width, args.device, size=states.shape[1])
    if model.backbone.fc1.in_features != states.shape[1]:
        parser.error("The checkpoint and verified training observations use different feature sets")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=args.device == "cuda")
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)
    size = len(actions)
    print(f"Training on {size} decisions", flush=True)
    best = (size + 1, float("inf"))
    pending: deque[Future[None]] = deque()
    if args.reward_every:
        levels = [names[name] for name in args.reward_levels]
        scope = ", ".join(args.reward_levels) if len(levels) <= 4 else f"{len(levels)} fixed levels"
        starts = "Standard starts" if args.reward_delays == [0] else f"{len(args.reward_delays)} fixed timings"
        plot = RewardPlot(
            args.output.with_suffix(".rewards.png"),
            "Greedy policy during training",
            xlabel="Epoch",
            ylabel=RETURN_LABEL,
            detail=f"{starts} on {scope}. One life per start, no search.",
            index="epoch",
            seconds=0,
        )

        def report(epoch: int) -> None:
            # Freeze before the next optimizer step. Bound queued copies if the CPU falls behind.
            while pending and (len(pending) >= 3 or pending[0].done()):
                pending.popleft().result()
            policy = deepcopy(model).cpu().eval()
            policy.timer_from_first_idle = True
            pending.append(probes.submit(probe_rewards, policy, levels, args.reward_delays, epoch, plot))

        report(0)
    for epoch in range(1, args.epochs + 1):
        for i in torch.randperm(size, device=args.device).split(args.batch):
            q = model(states[i], histories_[i])
            objective = loss(q, actions[i], returns[i])
            if visits is not None:
                # All games supervise the search distribution. Only completed levels supply winning returns.
                roots, past, policies = visits
                j = torch.randint(len(roots), (min(len(roots), 128),), device=args.device)
                logits = model(roots[j], past[j]) / 0.1
                objective = objective + 0.002 * F.cross_entropy(logits, policies[j])
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
        schedule.step()
        stop = False
        if epoch % 5 == 0 or epoch == args.epochs:
            with torch.no_grad():
                scores = torch.cat(
                    [model(x, h) for x, h in zip(states.split(2048), histories_.split(2048), strict=True)]
                )
                chosen = scores.gather(1, actions[:, None]).squeeze(1)
                alternatives = scores.scatter(1, actions[:, None], -torch.inf).amax(dim=1)
                gap = chosen - alternatives
                misses = int((gap <= 0).sum().item())
                minimum = gap.min().item()
                value = loss(scores, actions, returns).item()
            print(
                f"epoch={epoch} objective={value:.6f} training_errors={misses}/{size} min_gap={minimum:.5f}", flush=True
            )
            quality = (misses, value if misses else -minimum)
            if quality < best:
                best = quality
                torch.save(
                    {
                        "model": model.state_dict(),
                        "width": args.width,
                        "epoch": epoch,
                        "campaign": args.campaign,
                        **extra,
                    },
                    args.output,
                )
            # Keep some separation when moving from TF32 training to single-example CPU inference.
            stop = minimum >= 0.02
        if args.reward_every and (stop or epoch == args.epochs or epoch % args.reward_every == 0):
            report(epoch)
        if stop:
            break
    print(f"Fit network in {time.perf_counter() - loaded:.2f}s", flush=True)
    for task in pending:
        task.result()


def main() -> None:
    with ThreadPoolExecutor(1, initializer=torch.set_num_threads, initargs=(1,)) as probes:
        train(probes)


if __name__ == "__main__":
    main()
