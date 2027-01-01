"""Train the shared model after a block of ten value-guided collections."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import torch
from recipe_io import PLANS
from recipe_io import digest
from recipe_io import read
from torch.nn import functional as F

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.dataset import prioritize
from smb3.evaluate import play
from smb3.game import rom_path
from smb3.learn import BATCH
from smb3.learn import Feedback
from smb3.learn import Imitation
from smb3.learn import actions
from smb3.learn import refit_feedback
from smb3.learn import tensor
from smb3.metrics import scores
from smb3.policy import Network
from smb3.pretrain import catalog
from smb3.targets import Experts
from smb3.targets import prepare

DEVICE = torch.device("cuda")


WARMUP = 16


class Steps:
    def __init__(self, examples: Imitation, feedback: Feedback, seed: int) -> None:
        torch.manual_seed(seed)
        self.rng = torch.Generator(device=DEVICE).manual_seed(seed)
        self.model = Network().to(DEVICE).train()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.001, fused=True, capturable=True)
        self.totals = torch.zeros(2, device=DEVICE)
        self.examples = examples
        self.feedback = feedback
        self.graph = None

    def step(self, index: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        selected = self.examples.batch(self.rng)
        policy = F.cross_entropy(
            self.model.policy(self.model.encode(self.examples.x[selected])), self.examples.y[selected]
        )
        auxiliary = self.feedback.loss(self.model, index)
        (policy + 0.1 * auxiliary).backward()
        self.opt.step()
        self.totals += torch.stack((policy.detach(), auxiliary.detach()))

    def capture(self, index: torch.Tensor) -> None:
        self.index = index.clone()
        self.graph = torch.cuda.CUDAGraph()
        self.graph.register_generator_state(self.rng)
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.step(self.index)


def assemble(index: int, dest: Path, previous: Experts) -> Path:
    schedule = read(PLANS / "batches.json")
    period = schedule["period"]
    offset = period * (index - 2)
    folders = [Path("short") / f"v{n:02}" for n in range(offset + 1, offset + period + 1)]
    (dest / "traces").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path("R1-data/catalog.json"), dest / "catalog.json")
    rows = []
    summary = []
    checkpoint = Path("R1-polished/policy.pt") if index == 2 else Path(f"R{index - 1}-fit/policy.pt")
    for folder in folders:
        result = read(folder / "results.json")
        plan = read(folder / "plan.json")
        update = read(folder / "update.json")
        assert set(result["hosts"]) == set(schedule["roles"])
        assert (
            result["frames"]
            == schedule["frames"]
            == result["startup"] + sum(v["frames"] for v in result["hosts"].values())
        )
        assert digest(checkpoint) == update["actor"] == plan["sha256"]
        assert {v["actor"] for v in result["hosts"].values()} == {update["actor"]}
        checkpoint = folder / "updated.pt"
        assert digest(checkpoint) == update["updated"]
        trials = read(folder / "episodes.json")
        assert sum(r["visits"] for r in trials) == result["visits"] == sum(update["counts"])
        for row in trials:
            trace = folder / "traces" / f"{row['index']}.z"
            link = dest / "traces" / f"{len(rows)}.z"
            if not link.exists():
                os.link(trace, link)
            assert trace.samefile(link)
            rows.append(dict(row, index=len(rows), wave=folder.name))
        summary.append(dict(**plan, update=update, frames=result["frames"], visits=result["visits"]))
    assert len({r["seed"] for r in rows}) == len(rows)
    prioritize([r for r in rows if r["delay"] == 0 and (r["course"], 0) not in previous.covered])
    write_json(dest / "episodes.json", rows)
    write_json(
        dest / "summary.json",
        dict(frames=schedule["frames"] * len(folders), waves=summary, visits=sum(r["visits"] for r in rows)),
    )
    return checkpoint


def joint(path: Path, imitation: Imitation, feedback: Feedback, seed: int, lr: float) -> tuple[Network, dict]:
    step = Steps(imitation, feedback, seed)
    step.model.load_state_dict(Network.load(path).state_dict())
    step.opt.param_groups[0]["lr"] = lr
    parts = feedback.batches(step.rng)
    start = time.monotonic()
    for part in parts[:WARMUP]:
        step.step(part)
    step.capture(parts[WARMUP])
    for part in parts[WARMUP:]:
        if len(part) == BATCH:
            step.index.copy_(part)
            step.graph.replay()
        else:
            step.step(part)
    torch.cuda.synchronize()
    assert len(parts) == int(next(iter(step.opt.state.values()))["step"])
    loss = (step.totals / len(parts)).tolist()
    report = dict(updates=len(parts), rate=lr, policy=loss[0], auxiliary=loss[1], seconds=time.monotonic() - start)
    print("Joint update", report, flush=True)
    return step.model, report


def rehearse(net: Network, examples: Imitation, experts: Experts, updates: int, folder: Path) -> None:
    x, y = examples.x[: experts.rehearsal], examples.y[: experts.rehearsal]
    n = experts.campaign
    weights = torch.ones_like(y, dtype=torch.float)
    weights[:n] = 5
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00005, fused=True, weight_decay=0)
    best = None
    log = []
    start = time.monotonic()
    for i in range(updates + 1):
        if i % 50 == 0 or i == updates:
            with torch.no_grad():
                logits = net.policy(net.encode(x))
                losses = F.cross_entropy(logits, y, reduction="none")
                bad = logits.argmax(1) != y
                rank = (int(bad[:n].sum()), int(bad[: experts.routes].sum()), int(bad.sum()), float(losses[:n].max()))
                if best is None or rank < best:
                    best = rank
                    snapshot = {name: t.clone() for name, t in net.state_dict().items()}
                    chosen = i
                log.append(dict(step=i, rank=rank))
                if i % 1000 == 0:
                    print("Rehearse", i, rank, "best", best, round(time.monotonic() - start, 1), flush=True)
                if i == updates or float(losses.max()) < 0.5:
                    break
                # Refresh the difficult examples from every retained route, including recoveries.
                selected = torch.cat(
                    (
                        torch.arange(n, device=DEVICE),
                        n + torch.topk(losses[n:], min(32768, len(x) - n), sorted=False).indices,
                    )
                )
                active, labels, weight = x[selected], y[selected], weights[selected]
        if i in (updates // 2, updates * 3 // 4, updates * 9 // 10):
            optimizer.param_groups[0]["lr"] *= 0.3
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net.policy(net.encode(active)), labels, reduction="none")
        (loss * weight).mean().backward()
        optimizer.step()
    net.load_state_dict(snapshot)
    write_json(folder / "rehearsal.json", dict(history=log, chosen=chosen, rank=best, seconds=time.monotonic() - start))


def run_block(index: int, updates: int) -> None:
    source = Path(f"R{index}-data")
    folder = Path(f"R{index}-fit")
    old = Path(f"R{index - 1}-fit")
    seed = 4200000 + index
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    folder.mkdir(exist_ok=True)
    run = Run(folder, 32, rom_path, monitor=True)
    try:
        with run.stage("Merge guided visits"):
            fixed = Experts.load(old)
            actor = assemble(index, source, fixed)
            config = dict(
                source=str(source),
                experts=str(old),
                actor=str(actor),
                workers=32,
                device="cuda",
                passes=1,
                rehearsal=updates,
                seed=seed,
                limit=12000,
                rate=0.00002,
            )
            write_json(folder / "config.json", config)
            levels = catalog(source)
            data, experts = prepare(source, 32, fixed)
            assert int(data.counts.sum()) == read(source / "summary.json")["visits"]
            experts.save(folder)
            print("Outcomes", data.counts, "examples", len(experts.steps), "covered", len(experts.covered), flush=True)

        def greedy(path: Path) -> int:
            rows = run.map(play, [(path, s, 0, None, config["limit"]) for s in levels])
            result = scores(rows)
            print("Greedy", path, result["wins"], result["trials"], flush=True)
            write_json(folder / path.stem / "practice.json", rows)
            return result["wins"]

        with run.stage("Joint pass"), torch.cuda.stream(torch.cuda.Stream()):
            feedback = Feedback.load(data, DEVICE)
            imitation = Imitation(
                tensor(experts.steps["state"], DEVICE), actions(experts.steps, DEVICE), experts.campaign
            )
            net, metrics = joint(actor, imitation, feedback, seed, config["rate"])
            path = folder / "pass-1.pt"
            torch.save(net.state_dict(), path)
            metrics["wins"] = greedy(path)
            write_json(folder / "pass.json", metrics)
        with run.stage("Rehearse winning routes"):
            rehearse(net, imitation, experts, updates, folder)
            errors = imitation.errors(net)
        with run.stage("Update auxiliary heads"):
            loss = refit_feedback(net, feedback, torch.Generator(device=DEVICE).manual_seed(seed))
            assert all(torch.isfinite(v).all() for v in net.parameters())
            path = folder / "policy.pt"
            torch.save(net.state_dict(), path)
        with run.stage("Greedy validation"):
            wins = greedy(path)
            summary = dict(
                seed=seed,
                outcomes=data.counts.tolist(),
                visits=int(data.counts.sum()),
                decisions=len(data.step),
                imitation=len(experts.steps),
                rehearsal=experts.rehearsal,
                starts=len(experts.covered),
                repair_decisions=experts.rehearsal - experts.routes,
                campaign=experts.campaign,
                joint=metrics,
                refit=loss,
                errors=errors,
                wins=wins,
            )
            write_json(folder / "training.json", summary)
    finally:
        run.close()


if __name__ == "__main__":
    run_block(int(sys.argv[1]), int(sys.argv[2]))
