"""Select faster search wins that a single deterministic policy can imitate together."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from recipe_io import digest
from recipe_io import read

from mario_rl.runtime import write_json
from smb3.game import FRAME_SKIP
from smb3.targets import read_trace
from smb3.traces import SAMPLE


def grade(row: dict) -> tuple[int, int]:
    return row["time_left"], -(row["frames"] + row["delay"])


def faster(row: dict, old: dict, break_ties: bool) -> bool:
    frames = row["frames"] + row.get("delay", 0)
    if row["time_left"] < old["time_left"] or frames > old["frames"]:
        return False
    return row["time_left"] > old["time_left"] or (break_ties and frames < old["frames"])


def route_rows(folder: Path) -> list[dict]:
    path = folder / "episodes.json"
    rows = read(path)
    checked = folder / "rescore.json"
    if not checked.exists():
        return rows
    archive = read(checked)
    if archive["source"] != digest(path):
        raise ValueError("Replayed times belong to a different batch")
    wins = {str(row["index"]) for row in rows if row["result"] == "WIN" and not row["interrupted"]}
    updates = archive["updates"]
    if len(wins) != archive["verified"] or not wins.issuperset(updates):
        raise ValueError("Incomplete replay of winning routes")
    return [r | updates.get(str(r["index"]), {}) for r in rows]


def alternatives(
    batches: list[Path], baseline: dict[str, dict], waits: bool, break_ties: bool = False
) -> tuple[dict, dict]:
    starts = {}
    candidates = defaultdict(list)
    for folder in batches:
        for row in route_rows(folder):
            if row["interrupted"] or row["delay"] % FRAME_SKIP:
                continue
            if row["frames"] > 0:
                starts.setdefault((row["course"], row["delay"]), (folder, row))
            if row["result"] != "WIN" or (row["delay"] and not waits) or row.get("mistake") is not None:
                continue
            name = row["course"]
            old = baseline[name]
            if faster(row, old, break_ties):
                candidates[name].append((row, folder))
    return {
        name: sorted(items, key=lambda pair: grade(pair[0]), reverse=True) for name, items in candidates.items()
    }, starts


def from_entry(folder: Path, row: dict, starts: dict) -> np.ndarray | None:
    # Each delay begins with neutral input, so earlier delay trials supply
    # the exact observations seen while the controller is still released.
    delay = row["delay"]
    if delay % FRAME_SKIP:
        raise ValueError("A delay must fit the controller period")
    prefix = np.zeros(delay // FRAME_SKIP, dtype=SAMPLE)
    prefix["frames"] = FRAME_SKIP
    for i, point in enumerate(range(0, delay, FRAME_SKIP)):
        anchor = starts.get((row["course"], point))
        if anchor is None:
            return None
        prefix["state"][i] = read_trace(*anchor).live["state"][0]
    return np.concatenate([prefix, read_trace(folder, row).live])


def labels(data: np.ndarray) -> dict[bytes, int] | None:
    states = {}
    for state, pad in zip(data["state"], data["pad"], strict=True):
        if states.setdefault(state.tobytes(), int(pad)) != pad:
            return None
    return states


def conflicts(wanted: dict[bytes, int], protected: dict[bytes, int]) -> bool:
    return any(protected.get(key, pad) != pad for key, pad in wanted.items())


def compatible(data: np.ndarray, protected: dict[bytes, int]) -> bool:
    values = labels(data)
    if values is None or conflicts(values, protected):
        return False
    protected.update(values)
    return True


def baseline_rows(path: Path) -> dict[str, dict]:
    rows = read(path / "episodes.json")
    baseline = {row["course"]: row for row in rows}
    if len(baseline) != len(rows) or not all(r["result"] == "WIN" for r in rows):
        raise ValueError("An incomplete baseline cannot guard the next policy")
    return baseline


def select(
    batches: list[Path], base: Path, anchors: Path, out: Path, *, waits: bool = False, break_ties: bool = False
) -> list[dict]:
    out.mkdir()
    baseline = baseline_rows(base)
    pool, starts = alternatives(batches, baseline, waits, break_ties)
    protected = {}
    catalog = []
    for row in read(anchors / "catalog.json"):
        if row["kind"] == "canonical":
            continue
        data = np.fromfile(anchors / row["file"], dtype=SAMPLE)
        if not compatible(data, protected):
            raise ValueError("Preserved policy decisions do not agree")
        catalog.append(dict(row, file=str((anchors / row["file"]).resolve())))
    reference = {n: np.fromfile(base / f"{n}.samples", dtype=SAMPLE) for n in baseline}
    previous = {}
    shared = {}
    for name, data in reference.items():
        labels_for_course = labels(data)
        if labels_for_course is None or conflicts(labels_for_course, protected):
            raise ValueError(f"Unrepresentable baseline at {name}")
        for key, pad in labels_for_course.items():
            if key in previous:
                shared[key] = pad
            previous[key] = name
    protected.update(shared)
    chosen = []
    for name, original in baseline.items():
        for row, folder in pool.get(name, []):
            data = from_entry(folder, row, starts)
            if data is None:
                continue
            mapped = labels(data)
            if mapped is None or any(
                previous.get(k, name) != name and protected.get(k) != pad for k, pad in mapped.items()
            ):
                continue
            if compatible(data, protected):
                reference[name] = data
                chosen.append(
                    dict(
                        course=name,
                        wave=folder.name,
                        trial=row["index"],
                        seed=row["seed"],
                        time_saved=row["time_left"] - original["time_left"],
                        frames_saved=original["frames"] - row["frames"] - row["delay"],
                        delay=row["delay"],
                    )
                )
                break
        else:
            if not compatible(reference[name], protected):
                raise ValueError(f"Lost baseline labels for {name}")
    controls = np.concatenate(list(reference.values()))
    controls.tofile(out / "canonical.samples")
    catalog.insert(0, dict(kind="canonical", file="canonical.samples", frames=int(controls["frames"].sum())))
    write_json(out / "catalog.json", catalog)
    write_json(out / "choices.json", chosen)
    print(
        "Faster wins on",
        len(pool),
        "courses,",
        len(chosen),
        "compatible,",
        sum(r["time_saved"] for r in chosen),
        "ticks available",
        flush=True,
    )
    return chosen
