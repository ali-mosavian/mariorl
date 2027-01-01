"""Evaluate the frozen policy in fully rendered, first-life games from the packaged catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.evaluate import greedy
from smb3.game import BUTTONS
from smb3.game import Console
from smb3.game import rom_path
from smb3.metrics import scores
from smb3.policy import Network
from smb3.scenarios import CHECK
from smb3.scenarios import HELD_OUT
from smb3.scenarios import MISTAKES
from smb3.scenarios import SHIFT
from smb3.scenarios import TRAIN_DELAYS


class Direct:
    def __init__(self, path: Path) -> None:
        self.net = Network.load(path)

    def action(self, state: bytes) -> int:
        x = torch.from_numpy(np.frombuffer(state, dtype=np.uint8).copy()).unsqueeze(0)
        return BUTTONS[int(self.net.policy(self.net.encode(x)).argmax())]


@lru_cache(maxsize=1)
def network(path: Path) -> Direct:
    return Direct(path)


@torch.inference_mode()
def trial(path: Path, start: Start, delay: int, mistake: int | None, limit: int) -> dict:
    game = Console(render=True)
    game.load(start.state)
    game.planner = None
    waited = game.hold(0, delay)
    row = greedy(game, start.course, network(path), mistake=mistake, limit=limit)
    row["delay"] = delay
    if waited != delay:
        assert row["frames"] == 0 and game.signal()
        row["waited"] = waited
    return row


def evaluate(out: Path, folder: Path, jobs: int, splits: list[str]) -> None:
    config = json.loads((folder / "config.json").read_text())
    source = folder
    model = folder / "policy.pt"
    fingerprint = hashlib.sha256(model.read_bytes()).hexdigest()
    tests = {
        "zero": [(0, None)],
        "familiar": [(delay, None) for delay in CHECK if delay],
        "added": [(delay, None) for delay in TRAIN_DELAYS if delay not in CHECK],
        "held_out": [(delay, None) for delay in HELD_OUT],
        "shifted": [(delay, None) for delay in SHIFT],
        "recovery": [(0, step) for step in MISTAKES],
    }
    out.mkdir(parents=True)
    run = Run(out, jobs, rom_path, monitor=True)
    summary = {}
    try:
        with run.stage("Rendered map entry"):
            catalog = json.loads((source / "catalog.json").read_text())
            levels = starts(render=True)
            assert [(s.course.name, s.digest) for s in levels] == [(c["name"], c["digest"]) for c in catalog]
        metadata = dict(sha256=fingerprint, source=str(source), splits=splits, limit=config["limit"], workers=jobs)
        write_json(out / "config.json", metadata)
        for label in splits:
            with run.stage(label):
                before = int(run.meter[0])
                batch = [(model, s, d, m, config["limit"]) for d, m in tests[label] for s in levels]
                rows = run.map(trial, batch)
                assert len(rows) == len(levels) * len(tests[label])
                assert len({(r["course"], r["delay"], r["mistake"]) for r in rows}) == len(rows)
                assert (
                    sum(r.get("waited", r["delay"]) + r["frames"] + r["transition"] for r in rows)
                    == int(run.meter[0]) - before
                )
                assert run.meter[0] == run.meter[1]
                write_json(out / f"{label}.json", rows)
                result = scores(rows)
                result = result.get("recovery", result)
                write_json(out / f"{label}-scores.json", result)
                summary[label] = {k: v for k, v in result.items() if k != "by_course"}
                summary[label]["distinct"] = sum(bool(v["wins"]) for v in result["by_course"].values())
                summary[label]["perfect"] = sum(v["trials"] == v["wins"] for v in result["by_course"].values())
                print(label, summary[label])
                write_json(out / "summary.json", summary)
        assert hashlib.sha256(model.read_bytes()).hexdigest() == fingerprint
    finally:
        run.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    parser.add_argument("--splits", nargs="+", default=["zero", "familiar", "added", "held_out", "shifted", "recovery"])
    args = parser.parse_args()
    evaluate(args.out, args.fit, args.workers, args.splits)
