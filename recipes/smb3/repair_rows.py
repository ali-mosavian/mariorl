"""Build mutually exclusive policy and outcome targets from first-life recovery pairs."""

from __future__ import annotations

import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from recipe_io import read

from mario_rl.outcomes import Result
from mario_rl.runtime import write_json
from smb3.scenarios import MISTAKES
from smb3.scenarios import TRAIN_MISTAKES
from smb3.scenarios import perturb
from smb3.traces import SAMPLE
from smb3.traces import Trace


def load(folder: Path, row: dict) -> np.ndarray:
    steps = np.frombuffer(zlib.decompress((folder / row["file"]).read_bytes()), dtype=SAMPLE)
    assert int(steps["frames"].sum()) == row["frames"]
    return steps


def pair(data: Path, row: dict, other: dict, index: int, archive: Path) -> tuple[dict | None, np.ndarray, np.ndarray]:
    a, b = load(data, row), load(data, other)
    assert len(a) == 0 and len(b) == 0 or len(a) > 0 and len(b) > 0 and np.array_equal(a["state"][0], b["state"][0])
    if not len(a):
        return None, a, b
    trace = Trace()
    for steps, candidate in ((a, row), (b, other)):
        outcome = Result[candidate["result"]]
        score = {Result.WIN: 1.0, Result.DEATH: -1.0, Result.CUTOFF: 0.0}[outcome]
        leaf = trace.edge(-1, steps.tobytes())
        trace.visit(leaf, outcome, score)
    # The intervention precedes both paths. It is never a supervised action.
    result = dict(
        index=index,
        course=row["course"],
        intervention=row["mistake"],
        result=row["result"],
        changed=False,
        delay=0,
        frames=row["frames"],
        transition=row["transition"],
        visits=2,
        decisions=len(a) + len(b),
        branch_frames=row["frames"] + other["frames"],
        counts=dict(trace.counts),
    )
    block = trace.archive(a.tobytes())
    block.validate()
    block.check(result)
    (archive / f"{index}.z").write_bytes(block.pack())
    return result, a, b


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir()
    folder = out / "traces"
    folder.mkdir()
    pairs = set()
    feedback = []
    totals = Counter()
    frames = {}
    rows = []
    for arg in sys.argv[2:]:
        data = Path(arg)
        frames[arg] = read(data / "timing.json")["frames"]
        trials = read(data / "trials.json")
        for a, b in zip(trials[::2], trials[1::2], strict=True):
            assert a["method"] == "actor" and b["method"] == "teacher"
            assert all(a[k] == b[k] for k in ("course", "mistake", "forced", "previous", "elapsed"))
            assert (
                a["forced"] == perturb(a["previous"])
                and a["mistake"] in TRAIN_MISTAKES
                and a["mistake"] not in MISTAKES
            )
            key = a["course"], a["mistake"]
            assert key not in pairs
            pairs.add(key)
            totals[a["result"] + "/" + b["result"]] += 1
            rows.append(dict(course=a["course"], step=a["mistake"], actor=a["result"], teacher=b["result"]))
            record, student, teacher = pair(data, a, b, len(feedback), folder)
            if record is None:
                continue
            feedback.append(record)
            if a["result"] == "WIN":
                chosen, kind = student, "retained"
            elif b["result"] == "WIN":
                chosen, kind = teacher, "correction"
            else:
                continue
            rows[-1].update(kind=kind, decisions=len(chosen))
            name = f"{key[0]}.{key[1]}.samples"
            (out / name).write_bytes(chosen)
            rows[-1]["file"] = name
    assert {course for course, _ in pairs} == {r["name"] for r in read(Path("complete105/catalog.json"))}
    write_json(out / "outcomes.json", rows)
    write_json(out / "episodes.json", feedback)
    info = dict(
        results=totals,
        comparisons=len(rows),
        with_followup=len(feedback),
        frames=frames,
        targets=Counter(row.get("kind", "unused") for row in rows),
    )
    write_json(out / "summary.json", info)
    print(info)


if __name__ == "__main__":
    main()
