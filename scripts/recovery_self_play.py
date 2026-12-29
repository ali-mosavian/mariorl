"""Resume MCTS-guided self-play from a verified level policy, training a matched policy-only control."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import asdict
from dataclasses import dataclass
from itertools import count
from pathlib import Path

import torch

from mario_rl.core.reward_plot import RETURN_LABEL
from mario_rl.core.reward_plot import RewardPlot
from mario_rl.environment.fceumm import LEVELS
from mario_rl.training.interventions import Trial
from mario_rl.training.interventions import explore
from mario_rl.training.interventions import read_schedule
from mario_rl.training.interventions import seed_for
from mario_rl.training.moving_exploration import development as moving_schedule
from mario_rl.training.moving_exploration import mix
from mario_rl.training.moving_exploration import rehearse_late_starts
from mario_rl.training.recovery_data import campaign
from mario_rl.training.recovery_data import clean_replay
from mario_rl.training.recovery_data import prepare
from mario_rl.training.recovery_eval import by_level
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import evaluate
from mario_rl.training.recovery_eval import read
from mario_rl.training.recovery_eval import save
from mario_rl.training.recovery_eval import write_csv
from mario_rl.training.recovery_play import collect
from mario_rl.training.recovery_protocol import REHEARSAL
from mario_rl.training.recovery_protocol import independent
from mario_rl.training.recovery_protocol import make_protocol
from mario_rl.training.recovery_protocol import validate
from mario_rl.training.recovery_train import ARMS


@dataclass(frozen=True, slots=True)
class Settings:
    simulations: int = 16
    per_level: int = 12
    roots: int = 2
    cap: int = 1100
    steps: int = 1000


def completed_round(folder: Path) -> int | None:
    latest = folder / "latest.json"
    return read(latest)["completed"] if latest.exists() else None


def plots(folder: Path) -> dict[str, RewardPlot]:
    completed = completed_round(folder)
    names = {
        "policy": "Winning controls only",
        "risk": "Winning controls and failure targets",
        "selected": "Selected policy",
        "unguided": "Exploration without search",
        "guided": "MCTS-guided exploration",
    }
    return {
        name: RewardPlot(
            folder / f"{name}.rewards.png",
            title,
            xlabel="Self-play round",
            ylabel=RETURN_LABEL,
            detail="Fixed development starts, no search. Each level gets eight attempts."
            if name in (*ARMS, "selected")
            else "New training starts each round. Both runs use the same interventions.",
            index="round",
            seconds=0,
            publish_from=completed,
        )
        for name, title in names.items()
    }


def record(plot: RewardPlot, n: int, rows: list[dict]) -> None:
    plot.record([(r["discounted_return"], r["clear"]) for r in rows], step=n)


def paired(greedy: list[dict], guided: list[dict]) -> dict:
    def key(r: dict) -> tuple:
        return (*r["level"], r["delay"], r["requested"], r["intended"], r["forced"])

    reference = {key(r): r for r in greedy}
    if set(reference) != {key(r) for r in guided} or len(reference) != len(greedy) or len(greedy) != len(guided):
        raise ValueError("Exploration inputs do not match")
    return {
        "plain": sum(r["clear"] for r in greedy),
        "guided": sum(r["clear"] for r in guided),
        "rescued": sum(r["clear"] and not reference[key(r)]["clear"] for r in guided),
        "lost": sum(not r["clear"] and reference[key(r)]["clear"] for r in guided),
        "simulations": sum(r["simulations"] for r in guided),
        "guided_cpu": sum(r["cpu"] for r in guided),
    }


def location(folder: Path, candidate: dict) -> Path:
    return (
        folder / "baseline" if not candidate["round"] else folder / f"round-{candidate['round']:03d}" / candidate["arm"]
    )


def active(parent: Path, folder: Path, champion: dict) -> Path:
    path = parent if not champion["round"] else location(folder, champion) / "ram.pt"
    if digest(path) != champion["sha256"]:
        raise ValueError("Selected policy changed")
    return path


def qualifies(path: Path, directory: Path, workers: int) -> bool:
    standard = evaluate(path, independent([0]), directory / "standard", workers)
    if not all(r["clear"] for r in standard):
        return False
    file = directory / "campaign.json"
    if file.exists():
        result = read(file)
        if result["checkpoint"] != digest(path):
            raise ValueError("Campaign checkpoint mismatch")
        rows = result["rows"]
    else:
        rows = campaign(path, 0, True)
        save(file, {"checkpoint": digest(path), "rows": rows})
    return len(rows) == len(LEVELS) and all(r["clear"] for r in rows)


def select(
    parent: Path,
    folder: Path,
    incumbent: dict,
    candidates: list[dict],
    workers: int,
    *,
    clean_delays: list[int] | None = None,
) -> dict:
    def score(item: dict) -> int:
        return item["clears"] + item.get("moving", 0)

    # Stable sort retains the incumbent on ties, then favours the simpler policy-only controller.
    for item in sorted(candidates, key=score, reverse=True):
        if score(item) <= score(incumbent):
            break
        if item.get("moving", 0) < incumbent.get("moving", 0):
            continue
        path = active(parent, folder, item)
        dest = location(folder, item)
        if clean_delays:
            clean = evaluate(path, independent(clean_delays), dest / "unperturbed", workers)
            if not all(r["clear"] for r in clean):
                continue
        if qualifies(path, dest, workers):
            return item
    return incumbent


def candidate(path: Path, arm: str, n: int, rows: list[dict]) -> dict:
    stats = by_level(rows)[-1]
    return {
        "arm": arm,
        "round": n,
        "sha256": digest(path),
        **{k: stats[k] for k in ("clears", "recovered", "changed", "mean_return")},
    }


def train(parent: Path, folder: Path, n: int, steps: int, device: str) -> None:
    # CUDA is confined to this process. The CPU evaluator can still fork safely.
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "mario_rl.training.recovery_train",
            str(parent),
            str(folder),
            str(n),
            "--steps",
            str(steps),
            "--device",
            device,
        ],
        check=True,
    )


def run(
    parent: Path,
    folder: Path,
    settings: Settings,
    rounds: int,
    workers: int,
    device: str,
    forecast: bool = False,
    moving_after: int | None = None,
) -> None:
    torch.set_num_threads(1)
    cfg = validate(parent, folder)
    manifest = {"settings": asdict(settings), "protocol": digest(folder / "protocol.json")}
    if forecast:
        manifest["forecast"] = True
    path = folder / "settings.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Start a separate experiment for different settings")
    if moving_after is None and (folder / "movement-protocol.json").exists():
        raise ValueError("This run requires its original --moving-after setting")
    moving = []
    motion_charts = {}
    if moving_after is not None:
        if moving_after < 0 or not forecast or settings.per_level < 4:
            raise ValueError("Moving exploration requires forecasts and at least four starts per level")
        moving = moving_schedule(parent, folder, cfg, moving_after, workers)
        completed = completed_round(folder)
        motion_charts = {
            arm: RewardPlot(
                folder / f"moving-{arm}.rewards.png",
                f"Moving recovery · {arm}",
                xlabel="Self-play round",
                ylabel=RETURN_LABEL,
                detail="Fixed moving inputs on development starts. Each level gets eight attempts.",
                index="round",
                seconds=0,
                publish_from=completed,
            )
            for arm in (*ARMS, "selected")
        }
    save(path, manifest)
    charts = plots(folder)
    base = folder / "baseline"
    clean = evaluate(parent, independent(REHEARSAL), base / "clean", workers)
    clean_replay(parent, base, workers)
    if not all(r["clear"] for r in clean if r["delay"] == 0) or not all(
        r["clear"] for r in read(base / "campaign-0.json")
    ):
        raise ValueError("Teacher must clear all standard levels and the one-life campaign")
    validation = read_schedule(folder / "development.json")
    rows = evaluate(parent, validation, base / "development", workers)
    champion = candidate(parent, "baseline", 0, rows)
    for name in (*ARMS, "selected"):
        record(charts[name], 0, rows)
    history = []
    for n in count(1):
        if rounds and n > rounds:
            break
        stage = folder / f"round-{n:03d}"
        stage.mkdir(parents=True, exist_ok=True)
        focused = moving_after is not None and n > moving_after
        if focused and "moving" not in champion:
            rehearse_late_starts(parent, folder, cfg, workers)
            passed = evaluate(active(parent, folder, champion), moving, location(folder, champion) / "moving", workers)
            champion = champion | {"moving": sum(r["changed"] and r["clear"] for r in passed)}
            record(motion_charts["selected"], n - 1, passed)
        former = champion
        source = active(parent, folder, former)
        print("Round", n, "playing", former["arm"], former["round"], former["sha256"][:12], flush=True)
        jobs = explore(list(LEVELS), cfg["train_delays"], settings.per_level, cfg["seed"], n)
        forecasts = None
        targeted = 0
        sampling_cpu = 0.0
        if forecast:
            starts = [Trial(lv, delay) for lv, delay in sorted({(t.level, t.delay) for t in jobs})]
            evaluate(source, starts, stage / "forecast", workers, cap=settings.cap)
            forecasts = stage / "forecast.json"
            if focused:
                jobs, targeted, sampling_cpu = mix(jobs, forecasts, seed_for(cfg["seed"], "movement", n), workers)
                print("Moving exploration", targeted, "/", len(jobs), "CPU", round(sampling_cpu, 2), flush=True)
        plain = evaluate(source, jobs, stage / "unguided", workers, cap=settings.cap)
        record(charts["unguided"], n, plain)
        guided = collect(
            source,
            jobs,
            stage / "games",
            workers,
            seed=seed_for(cfg["seed"], "search", n),
            simulations=settings.simulations,
            roots=settings.roots,
            cap=settings.cap,
            forecasts=forecasts,
            tracking=focused,
        )
        record(charts["guided"], n, guided)
        effect = paired(plain, guided)
        effect["plain_cpu"] = read(stage / "unguided.json")["cpu"]
        if forecasts is not None:
            effect["forecast_cpu"] = read(forecasts)["cpu"]
            effect["motion_probes"] = sum(r.get("motion_probes", 0) for r in guided)
            effect["plan_clears"] = sum(r["clear"] and bool(r.get("repair")) for r in guided)
        print("Search comparison", effect, flush=True)
        prepare(stage, workers)
        train(parent, folder, n, settings.steps, device)
        candidates = []
        for arm in ARMS:
            dest = stage / arm
            path = dest / "ram.pt"
            print("Evaluating", n, arm, flush=True)
            rows = evaluate(path, validation, dest / "development", workers)
            record(charts[arm], n, rows)
            candidates.append(candidate(path, arm, n, rows))
            if focused:
                passed = evaluate(path, moving, dest / "moving", workers)
                record(motion_charts[arm], n, passed)
                candidates[-1]["moving"] = sum(r["changed"] and r["clear"] for r in passed)
        decision = stage / "selection.json"
        if decision.exists():
            previous = read(decision)
            if (previous["actor"], previous["candidates"]) != (former, candidates) or previous["selected"] not in [
                former,
                *candidates,
            ]:
                raise ValueError("Saved round does not match the lineage")
            champion = previous["selected"]
        else:
            champion = select(
                parent, folder, former, candidates, workers, clean_delays=cfg["development_delays"] if focused else None
            )
            save(decision, {"actor": former, "candidates": candidates, "selected": champion, "comparison": effect})
        kept = read(location(folder, champion) / "development.json")["rows"]
        record(charts["selected"], n, kept)
        if focused:
            record(motion_charts["selected"], n, read(location(folder, champion) / "moving.json")["rows"])
        history.append(
            {
                "round": n,
                "actor": former["arm"],
                "source_round": former["round"],
                **effect,
                **{c["arm"]: c["clears"] for c in candidates},
                "selected_round": champion["round"],
                "selected_arm": champion["arm"],
                "development": champion["clears"],
                "recovered": champion["recovered"],
                "changed": champion["changed"],
            }
        )
        if moving_after is not None:
            history[-1].update(
                targeted=targeted,
                sampling_cpu=sampling_cpu,
                moving_policy=candidates[0].get("moving"),
                moving_risk=candidates[1].get("moving"),
                moving_selected=champion.get("moving"),
            )
        if not (folder / f"round-{n + 1:03d}" / "selection.json").exists():
            write_csv(folder / "rounds.csv", history)
            save(folder / "latest.json", {"completed": n, "selected": champion, "candidates": candidates})
        print("Selected after round", n, champion, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--schedules", type=Path, help="Directory with the original delays.json and forced.json for a new experiment"
    )
    parser.add_argument(
        "--rounds", type=int, default=3, help="Total completed rounds, or 0 to keep playing until stopped"
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--moving-after",
        type=int,
        help="After this round, target moving inputs in three of four games and require moving and unperturbed validation",
    )
    parser.add_argument(
        "--forecast", action="store_true", help="Include the current policy's clean rollout and motion repairs in MCTS"
    )
    for option, default in asdict(Settings()).items():
        parser.add_argument("--" + option.replace("_", "-"), type=int, default=default)
    args = parser.parse_args()
    settings = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
    if (
        args.rounds < 0
        or args.workers < 1
        or settings.per_level < 1
        or settings.steps < 1
        or settings.roots not in (1, 2)
        or settings.cap < 311
        or settings.simulations <= 8
        or (args.forecast and settings.simulations < 12)
    ):
        parser.error("Invalid round, worker count or search settings")
    if not (args.experiment / "protocol.json").exists():
        if not args.schedules:
            parser.error("A new run needs --schedules")
        make_protocol(args.pretrained, args.experiment, args.schedules)
    run(
        args.pretrained,
        args.experiment,
        settings,
        args.rounds,
        args.workers,
        args.device,
        args.forecast,
        args.moving_after,
    )


if __name__ == "__main__":
    main()
