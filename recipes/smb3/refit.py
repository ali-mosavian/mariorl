"""Train the network on verified recovery routes and gate checkpoints on the full standard start set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from evaluate_frozen import trial
from fit_block import rehearse
from full_focus import rehearse as focus
from margin import sharpen
from recipe_io import PLANS
from recipe_io import read

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.game import rom_path
from smb3.learn import Feedback
from smb3.learn import Imitation
from smb3.learn import actions
from smb3.learn import refit_feedback
from smb3.learn import tensor
from smb3.metrics import scores
from smb3.policy import Network
from smb3.pretrain import catalog
from smb3.targets import Branches
from smb3.targets import Experts
from smb3.targets import demonstrations
from smb3.traces import SAMPLE

GPU = torch.device("cuda")


def verified(path: Path) -> Experts:
    pairs = []
    for row in sorted(
        read(path / "catalog.json"),
        key=lambda r: (r["delay"] != 0, Path(r.get("folder", path)) != Path("verified"), r["delay"]),
    ):
        steps = np.fromfile(Path(row.get("folder", path)) / f"{row['course']}.{row['delay']}.samples", dtype=SAMPLE)
        assert steps["frames"].sum() == row["frames"]
        pairs.append((dict(row, primary=row["delay"] == 0), steps))
    return Experts.merge(None, pairs)


def collect_targets(sources: list[Path]) -> Branches:
    parts = []
    for folder in sources:
        demonstrations(folder, 16, feedback=parts)
    return Branches.combine(parts)


def train(stage: str) -> None:
    plan = read(PLANS / "search.json")["fits"][stage]
    out = Path(stage)
    source = Path(plan["base"])
    duration = plan["steps"]
    feedback = [Path(p) for p in plan["feedback"]]
    feedback.extend(Path(p) for p in plan.get("optional_feedback", []) if (Path(p) / "episodes.json").exists())
    out.mkdir()
    seed = 910001
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    run = Run(out, 24, rom_path)
    try:
        data = Path("../beam300-data")
        levels = catalog(data)
        write_json(out / "catalog.json", read(data / "catalog.json"))
        p = Path(plan.get("training_set", "verified"))
        rows = read(p / "catalog.json")
        write_json(out / "routes.json", rows)
        experts = verified(p)
        print("Verified", len(experts.covered), experts.campaign, experts.routes, flush=True)
        net = Network.load(source).to(GPU)
        x = tensor(experts.steps["state"], GPU)
        y = actions(experts.steps, GPU)
        demo = Imitation(x, y, experts.campaign)
        write_json(
            out / "config.json",
            dict(
                source=str(data),
                limit=12000,
                from_model=str(source),
                steps=duration,
                seed=seed,
                training_set=str(p),
                feedback=[str(f) for f in feedback],
            ),
        )
        with run.stage("Verified route rehearsal"):
            if duration:
                trainer = focus if plan.get("focus") else rehearse
                trainer(net, demo, experts, duration, out)
            if plan.get("sharpen", True):
                sharpen(net, demo, experts, out)
        with run.stage("Rendered single network"):
            path = out / "candidate.pt"
            torch.save(net.state_dict(), path)
            plays = run.map(trial, [(path, level, 0, None, 12000) for level in levels])
            won = {r["course"] for r in plays if r["result"] == "WIN"}
            old = {
                r["course"]
                for r in read(
                    source.parent / "zero.json"
                    if (source.parent / "zero.json").exists()
                    else source.parent / "policy" / "practice.json"
                )
                if r["result"] == "WIN"
            }
            write_json(out / "zero.json", plays)
            stats = scores(plays)
            write_json(out / "statistics.json", stats)
            print(
                len(won),
                "won. Lost",
                sorted(old - won),
                "New",
                sorted(won - old),
                "Remaining",
                sorted({level.course.name for level in levels} - won),
                flush=True,
            )
            if old - won:
                raise RuntimeError(f"Lost standard starts: {sorted(old - won)}")
        if feedback:
            with run.stage("Recalibrate on complete search feedback"):
                previous = {k: v.clone() for k, v in net.state_dict().items() if k.startswith(("body.", "policy."))}
                raw = collect_targets(feedback)
                fb = Feedback.load(raw, GPU)
                loss = refit_feedback(net, fb, torch.Generator(device=GPU).manual_seed(seed))
                assert all(torch.equal(net.state_dict()[k], v) for k, v in previous.items())
                write_json(
                    out / "feedback.json", dict(outcomes=raw.counts.tolist(), visits=int(raw.counts.sum()), loss=loss)
                )
                print("Feedback", raw.counts, loss, flush=True)
        torch.save(net.state_dict(), out / "policy.pt")
    finally:
        run.close()


if __name__ == "__main__":
    train(sys.argv[1])
