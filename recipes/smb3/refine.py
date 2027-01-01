"""Rehearse winning routes and refit the value and outcome predictions on the same search data."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import torch
from recipe_io import read
from torch.nn import functional as F

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.evaluate import play
from smb3.game import rom_path
from smb3.learn import Feedback
from smb3.learn import actions
from smb3.learn import refit_feedback
from smb3.learn import tensor
from smb3.metrics import scores
from smb3.policy import Network
from smb3.pretrain import catalog
from smb3.targets import Experts
from smb3.targets import prepare

GPU = torch.device("cuda")
RATE = 0.00005


def fit(net: Network, experts: Experts, out: Path, updates: int) -> int:
    x = tensor(experts.steps["state"][: experts.rehearsal], GPU)
    y = actions(experts.steps[: experts.rehearsal], GPU)
    w = torch.ones_like(y, dtype=torch.float)
    w[: experts.campaign] = 4
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, fused=True, weight_decay=0)
    best = None
    started = time.monotonic()
    history = []
    for step in range(updates + 1):
        if step in (5000, 9000, 11000):
            opt.param_groups[0]["lr"] *= 0.25
        opt.zero_grad(set_to_none=True)
        logits = net.policy(net.encode(x))
        loss = F.cross_entropy(logits, y, reduction="none")
        if step % 100 == 0:
            errors = logits.argmax(1) != y
            rank = (
                int(errors[: experts.campaign].sum()),
                int(errors.sum()),
                float(loss[: experts.campaign].detach().max()),
                float(loss.detach().max()),
            )
            if best is None or rank < best:
                best = rank
                selected = step
                snap = {k: v.detach().clone() for k, v in net.state_dict().items()}
            history.append(
                dict(
                    step=step,
                    primary_errors=rank[0],
                    route_errors=rank[1],
                    lr=opt.param_groups[0]["lr"],
                    seconds=time.monotonic() - started,
                )
            )
            if step % 1000 == 0:
                print("Rehearsal", step, rank[:2], "best", best[:2], round(time.monotonic() - started, 1), flush=True)
            if step == updates or rank[3] < 0.5:
                break
        (loss * w).mean().backward()
        opt.step()
    net.load_state_dict(snap)
    write_json(out / "rehearsal.json", dict(selected=selected, rank=best, history=history))
    print("Selected", selected, best)
    return step


def refine(folder: Path, out: Path, updates: int) -> None:
    config = read(folder / "config.json")
    data = Path(config["source"])
    out.mkdir()
    seed = config["seed"]
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    run = Run(out, config["workers"], rom_path, monitor=True)
    try:
        write_json(out / "config.json", dict(config, out=str(out), refinement=updates))
        net = Network.load(folder / "policy.pt").to(GPU).train()
        experts = Experts.load(folder)
        with run.stage("Rehearse"):
            fit(net, experts, out, updates)
        with run.stage("Value and outcome training"):
            fixed = Experts.load(Path(config["experts"])) if config.get("experts") else None
            traces, replay = prepare(data, run.workers, fixed)
            if replay.steps.tobytes() != experts.steps.tobytes():
                raise RuntimeError("Training routes changed during rehearsal")
            feedback = Feedback.load(traces, GPU)
            old = {k: t.clone() for k, t in net.state_dict().items() if k.startswith(("body.", "policy."))}
            loss = refit_feedback(net, feedback, torch.Generator(device=GPU).manual_seed(seed))
            if not all(torch.equal(net.state_dict()[k], v) for k, v in old.items()):
                raise RuntimeError("Value training changed the policy")
            print("Auxiliary loss", loss)
            path = out / ("policy.pt" if fixed else "refined.pt")
            torch.save(net.state_dict(), path)
            if path.name != "policy.pt":
                shutil.copyfile(path, out / "policy.pt")
        with run.stage("Greedy verification"):
            levels = catalog(data)
            rows = run.map(play, [(path, s, 0, None, config["limit"]) for s in levels])
            stats = scores(rows)
            print("Greedy", stats["wins"], stats["trials"])
            write_json(out / "practice.json", rows)
            write_json(out / "scores.json", stats)
    finally:
        run.close()


if __name__ == "__main__":
    refine(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
