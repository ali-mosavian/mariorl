"""Rebuild one policy from an empty run directory. The only external training input is the ROM."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from .collect import generate
from .demos import name
from .demos import read
from .evaluate import evaluate
from .evaluate import report
from .evaluate import sweep
from .game import LEVELS
from .learning import imitate
from .learning import learn_search
from .plots import Probes
from .policy import ACTIONS
from .policy import Policy
from .practice import SMALL
from .replay import Branches
from .runtime import Run
from .runtime import cores
from .runtime import write_json
from .selfplay import late_opening
from .selfplay import play
from .targets import Targets
from .trajectories import Result


def demos(out: Path, small: bool) -> list[Path]:
    games = [p for d in (0, 1) for p in sorted((out / f"game-{d}").glob("*.npz"))]
    starts = [p for p in sorted((out / "practice").glob("*.npz")) if not small or int(p.stem.split("-")[-1]) in SMALL]
    if len(games) != 64 or len(starts) != (32 * len(SMALL) if small else 756):
        raise ValueError("Incomplete demonstrations")
    return games + starts


class Training:
    def __init__(self, run: Run, device: str) -> None:
        torch.manual_seed(28)
        torch.set_float32_matmul_precision("high")
        self.device = device
        self.net = Policy().to(device)
        self.outcomes = nn.Linear(self.net.width, ACTIONS * len(Result)).to(device)
        self.run = run
        self.probes = Probes(run)

    def branches(self, files: list[Path], tag: str, passes: int, lr: float, targets: Targets | None = None) -> None:
        with self.run.stage(f"{tag} branch replay"):
            data = Branches.load(self.run, files, self.device)
            print(tag, data.counts, flush=True)
        with self.run.stage(f"{tag} branch learning"):
            learn_search(self.net, self.outcomes, data, self.run.out / f"{tag}-search.json", passes, lr, targets)

    def fit(self, targets: Targets, phase: str, epochs: int, lr: float, checkpoint: Path) -> None:
        metrics = dict(
            accepted=targets.accepted,
            skipped=targets.skipped,
            new_selfplay_decisions=targets.added,
            decisions=len(targets.state),
            epochs=[],
        )
        print(
            f"{phase} on {targets.accepted} verified routes, {len(targets.state)} decisions ({targets.added} new from self-play)",
            flush=True,
        )
        best = None
        with self.run.stage(f"{phase} imitation and greedy probes"):
            self.probes.add(self.net, phase, 0)
            for item in imitate(self.net, targets, epochs, lr):
                metrics["epochs"].append(item)
                quality = (item["errors"], -item["margin"])
                if best is None or quality < best:
                    best = quality
                    self.net.save(checkpoint)
                    metrics["selected_epoch"] = item["epoch"]
                write_json(checkpoint.with_suffix(".json"), metrics)
                if item["stop"] or item["epoch"] % 10 == 0 or item["epoch"] == 1:
                    self.probes.add(self.net, phase, item["epoch"])
                else:
                    self.probes.flush(False)
            self.probes.flush()
        self.net = Policy.load(checkpoint, self.device).train()

    def pretrain(self) -> None:
        out = self.run.out
        self.branches(sorted((out / "trees").rglob("*.npz")), "initial", 3, 0.00055)
        with self.run.stage("initial verified targets"):
            targets = Targets.load(demos(out, True), [], self.device)
        self.fit(targets, "Pretraining", 210, 0.0001, out / "pretrained.pt")

    def selfplay(self, *, use_value: bool = False) -> None:
        out = self.run.out
        delays = (0, 1, 4, 12, 30)
        with self.run.stage("pretrained greedy starts"):
            original = sweep(self.run, out / "pretrained.pt", delays, False)
            baseline = report(original, delays)
            greedy = {(r["level"], r["delay"]): r for r in original}
            write_json(out / "pretrained-starts.json", baseline)
            print(f"Before search {baseline['clears']}/{baseline['starts']} greedy starts", flush=True)
        with self.run.stage("guided self-play and openings"):
            jobs = [self.run.submit(play, out, level, d, use_value) for d in delays for level in LEVELS]
            late = self.run.map(late_opening, [(out, d) for d in range(312, 316)])
            rows = [job.result() for job in jobs]
            exploration = Counter()
            for item in rows:
                level, d = item["level"], item["delay"]
                before = greedy[level, d]
                item["unaided"] = before["clear"]
                if item["clear"]:
                    moves = read(out / "selfplay" / f"{name(level)}-{d:03d}.npz")
                    item["changed"] = moves != bytes(map(int, before["actions"]))
                exploration.update(item["exploration"])
            summary = report(rows, delays)
            summary["leaf"] = "value" if use_value else "progress"
            summary["exploration"] = dict(exploration)
            summary["changed_wins"] = sum(r["unaided"] and r.get("changed", False) for r in rows)
            summary["gained"] = sum(r["clear"] and not r["unaided"] for r in rows)
            summary["lost"] = sum(r["unaided"] and not r["clear"] for r in rows)
            write_json(out / "selfplay.json", dict(summary=summary, starts=rows, openings=late))
            print(
                f"Guided self-play {summary['clears']}/{len(rows)} with {sum(r['simulations'] for r in rows)} simulations",
                flush=True,
            )
        with self.run.stage("all verified targets"):
            fixed = demos(out, False) + sorted((out / "openings").glob("*.npz"))
            targets = Targets.load(fixed, sorted((out / "selfplay").glob("*.npz")), self.device)
        self.branches(sorted((out / "feedback").rglob("*.npz")), "feedback", 2, 0.00008, targets)
        self.fit(targets, "Self-play", 180, 0.00002, out / "policy.pt")
        self.run.milestones["final_checkpoint"] = self.run.elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--leaf", choices=("progress", "value"), default="progress")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run = Run(args.out, args.workers)
    try:
        generate(run)
        trainer = Training(run, "cuda" if torch.cuda.is_available() else "cpu")
        trainer.pretrain()
        trainer.selfplay(use_value=args.leaf == "value")
        evaluate(run, args.out / "policy.pt", args.out / "evaluation")
    finally:
        run.close()


if __name__ == "__main__":
    main()
