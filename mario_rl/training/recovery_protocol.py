"""Freeze the original benchmark, new recovery tests and promotion split before self-play."""

from __future__ import annotations

import json
from pathlib import Path

from mario_rl.environment.fceumm import LEVELS
from mario_rl.training.interventions import Trial
from mario_rl.training.interventions import probe
from mario_rl.training.interventions import read_schedule
from mario_rl.training.interventions import schedule
from mario_rl.training.recovery_eval import digest
from mario_rl.training.recovery_eval import read

REHEARSAL = (0, 1, 2, 3, 12, 16, 24, 30)
TESTS = ("forced", "novel", "late")
SEED = 291217


def independent(delays: list[int] | tuple[int, ...]) -> list[Trial]:
    return [Trial(level, d) for level in LEVELS for d in delays]


def make_protocol(parent: Path, folder: Path, schedules: Path) -> None:
    delays = read(schedules / "delays.json")
    development = delays["validation"][:8]
    levels = list(LEVELS)
    jobs = {
        "development": probe(levels, development, SEED),
        "forced": read_schedule(schedules / "forced.json"),
        "late": probe(levels, delays["audit"][:10], SEED + 1, late=True),
        "novel": probe(levels, delays["audit"][10:20], SEED + 3),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, trials in jobs.items():
        path = folder / f"{name}.json"
        data = json.dumps(schedule(trials), indent=2) + "\n"
        if path.exists() and path.read_text() != data:
            raise ValueError(f"Existing {name} schedule differs")
        path.write_text(data)
    spec = {
        "parent": digest(parent),
        "parent_name": parent.parent.name,
        "seed": SEED,
        "train_delays": [x for x in delays["training_candidates"] if x <= 308],
        "development_delays": development,
        "clean": [17, 20, 23, 26, 29, 40, 61, 77, 103, 127],
        "far": [391, 401, 414, 423, 433, 442, 453, 464, 472, 485],
        "eval_hashes": {name: digest(folder / f"{name}.json") for name in jobs},
        "selection": "Only development interventions and clean training starts determine promotion. Require all standard starts and a one-life game without search. Maximise development clears. Keep incumbent on exact ties. Report matched treatment and control after the same update count.",
        "ablation": "Share search games, policy demonstrations and minibatches. Both actors start from the same pretrained policy. Only treatment receives matched value and death labels. Keep arm weights separate.",
        "tests": "Hold the historical forced schedule, novel intervention sets, clean delayed starts and longer delays for frozen policies. Larger-shift deaths before control and unchanged forced actions count separately. Guided comparison uses equal simulation budgets and includes CPU time.",
    }
    with (folder / "protocol.json").open("x") as stream:
        stream.write(json.dumps(spec, indent=2) + "\n")


def validate(parent: Path, folder: Path) -> dict:
    cfg = read(folder / "protocol.json")
    if digest(parent) != cfg["parent"]:
        raise ValueError("Unexpected pretrained policy")
    reserved = set(cfg["clean"]) | set(cfg["far"])
    for name in ("development", *TESTS):
        file = folder / f"{name}.json"
        if digest(file) != cfg["eval_hashes"][name]:
            raise ValueError(f"Modified {name} schedule")
        jobs = read_schedule(file)
        delays = {t.delay for t in jobs}
        if len(delays) * len(LEVELS) != len(jobs) or len(jobs) != len(set(jobs)):
            raise ValueError(f"Incomplete {name} schedule")
        if name == "development" and delays != set(cfg["development_delays"]):
            raise ValueError("Unexpected promotion trials")
        if name != "development" and delays.intersection(cfg["development_delays"]):
            raise ValueError("Promotion and test starts overlap")
        reserved.update(delays)
    if reserved.intersection(set(cfg["train_delays"]) | set(REHEARSAL)) or not cfg["train_delays"]:
        raise ValueError("Training starts overlap evaluation")
    return cfg
