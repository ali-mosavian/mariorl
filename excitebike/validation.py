"""Fixed greedy validation cases for the self-play loop. Confirmation is evaluated separately."""

from __future__ import annotations

import hashlib
from pathlib import Path

from mario_rl.runtime import Run
from mario_rl.runtime import write_json

from .evaluate import play
from .evaluate import summary
from .evaluate import test_cases
from .game import COURSES
from .riding import DEV_DELAYS
from .riding import DEV_TILTS


def validate(run: Run, policy: Path, folder: Path) -> dict:
    groups = {
        "standard": test_cases(policy, (0,)),
        "delays": test_cases(policy, DEV_DELAYS),
        "tilt_challenge": [(policy, m, t, 0, True, i) for m, t in COURSES for i in DEV_TILTS],
        "tilt_final": [(policy, m, t, 0, True, i, False, "final") for m, t in COURSES for i in DEV_TILTS],
        "campaigns": [(policy, m, 1, 0, True, -1, True) for m in "AB"],
    }
    work = [(name, args) for name, cases in groups.items() for args in cases]
    with run.stage(f"{folder.name} greedy validation"):
        scores = {}
        trials = run.map(play, [args for _, args in work])
        for name in groups:
            seqs = [rows for (tag, _), rows in zip(work, trials, strict=True) if tag == name]
            rows = [r for seq in seqs for r in seq]
            write_json(folder / f"{name}.json", rows)
            scores[name] = summary(rows) if name != "campaigns" else [[r["rank"] for r in seq] for seq in seqs]
        scores["sha256"] = hashlib.sha256(policy.read_bytes()).hexdigest()
        scores["pairs"] = sum(scores[name]["pairs"] for name in ("delays", "tilt_challenge", "tilt_final"))
        scores["campaign_firsts"] = sum(rank == 1 for seq in scores["campaigns"] for rank in seq)
        write_json(folder / "validation.json", scores)
        print(scores, flush=True)
        return scores
