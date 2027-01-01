"""Export one selected network with the exact standard-start evaluation for portable replay checks."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
from progress import budget
from recipe_io import digest
from recipe_io import read
from verify import from_power

from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.traces import SAMPLE


def export(run: Path, out: Path) -> None:
    config = read(run / "run.json")
    schedule = config["schedule"]
    progress = read(run / "progress.json")[-1]
    if progress["frames"] < budget(schedule):
        raise ValueError("Training budget has not been reached")
    final = run / f"policy-{progress['turn']:02}"
    selection = read(final / "selection.json")
    evaluated = run / selection["evaluation"]
    rows = read(evaluated / "episodes.json")
    actual = digest(final / "policy.pt")
    if actual != selection["sha256"]:
        raise ValueError("Selected policy checksum mismatch")
    levels = starts(render=True)
    if [r["course"] for r in rows] != [s.course.name for s in levels] or not all(r["result"] == "WIN" for r in rows):
        raise ValueError("Selected policy did not cover all starts")
    out.mkdir(parents=True)
    model = out / "policy.pt"
    shutil.copyfile(final / "policy.pt", model)
    write_json(
        out / "feedback.json",
        dict(sha256=actual, source=config["actor"], frames=progress["frames"]),
    )
    write_json(out / "config.json", dict(limit=schedule["limit"], time_bonus=schedule["time_bonus"]))
    write_json(
        out / "catalog.json", [dict(course=asdict(s.course), name=s.course.name, digest=s.digest) for s in levels]
    )
    write_json(
        out / "zero.json",
        [
            dict(
                course=r["course"],
                delay=0,
                frames=r["frames"],
                result=r["result"],
                transition=r["transition"],
                mistake=None,
                changed=False,
            )
            for r in rows
        ],
    )
    decisions = []
    for r in rows:
        data = np.fromfile(evaluated / f"{r['course']}.samples", dtype=SAMPLE)
        if int(data["frames"].sum()) != r["frames"]:
            raise ValueError("Decision counts disagree")
        decisions.append(
            dict(course=r["course"], decisions=len(data), sha256=hashlib.sha256(data["pad"].tobytes()).hexdigest())
        )
    write_json(out / "decisions.json", decisions)
    world = from_power(model, False)
    write_json(out / "power-on.json", world)
    print(actual, len(rows), world["reached"], world["frames"])
    for file in ("evaluate_frozen.py", "verify.py"):
        shutil.copyfile(Path(__file__).with_name(file), out / file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    export(**vars(parser.parse_args()))
