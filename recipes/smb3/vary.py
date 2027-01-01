"""Cross-play successful training controls in real start states. Keep only rendered, verified clears."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from keeper import regenerate
from keeper import replay
from recipe_io import PLANS
from recipe_io import digest
from recipe_io import read

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.collect import Start
from smb3.game import Console
from smb3.game import rom_path
from smb3.overworld import finish
from smb3.pretrain import catalog
from smb3.scenarios import HELD_OUT
from smb3.scenarios import SHIFT
from smb3.scenarios import TRAIN_DELAYS

PHASES = tuple(sorted(set(TRAIN_DELAYS) | set(range(1, max(TRAIN_DELAYS) + 1, 2)) - set(HELD_OUT)))
assert not set(PHASES).intersection((*HELD_OUT, *SHIFT))


def play(g: Console, start: Start, pads: bytes, delay: int) -> bytes | None:
    g.load(start.state)
    if g.hold(0, delay) != delay or g.signal():
        return None
    for i in range(0, len(pads) + 160, 4):
        pad = pads[i] if i < len(pads) else pads[-1]
        duration = g.hold(pad, 4)
        if g.signal():
            won, _ = finish(g, start.course)
            if won:
                return (pads + bytes([pads[-1]]) * 164)[: i + duration]
            return None
    return None


def vary(start: Start, existing: list[dict], folder: Path) -> dict:
    g = Console()
    assert g.env.jit_active
    name = start.course.name
    base = {row["delay"]: (Path(row["folder"]) / f"{name}.{row['delay']}.buttons").read_bytes() for row in existing}
    assert 0 in base and set(base) <= set(TRAIN_DELAYS)
    rows = []
    attempts = 0
    for d in reversed(PHASES):
        if d in base:
            continue
        tests = []
        for anchor in sorted(base, key=lambda k: abs(d - k)):
            pads = base[anchor]
            diff = abs(anchor - d)
            if anchor > d and not diff % 4:
                tests.append((anchor, bytes(diff) + pads))
            tests.append((anchor, pads))
            shift = 4 * round((d - anchor) / 4)
            if shift > 0 and shift < len(pads) - 4:
                tests.append((anchor, pads[shift:]))
            if shift < 0:
                tests.append((anchor, bytes(-shift) + pads))
        used = set()
        for src, pads in tests:
            if pads in used:
                continue
            used.add(pads)
            attempts += 1
            if live := play(g, start, pads, d):
                r = replay(start, live, d, f"training replay at {src}", folder)
                rows.append(dict(r, folder=str(folder)))
                break
    return {"course": name, "attempts": attempts, "new": rows}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir()
    run = Run(out, 32, rom_path, monitor=True)
    try:
        starts = {s.course.name: s for s in catalog(Path("../beam300-data"))}
        entries = {(r["course"], r["delay"]): dict(r, folder="verified") for r in read(Path("verified/catalog.json"))}
        with run.stage("Reproduce prior clean training wins"):
            jobs = []
            for tag in sys.argv[2:]:
                path = Path(tag) / "policy.pt"
                print(path, digest(path))
                for split in ("familiar", "added"):
                    for row in read(Path(tag + "-eval", split + ".json")):
                        key = row["course"], row["delay"]
                        if row["result"] == "WIN" and key not in entries:
                            assert not row["changed"] and row["delay"] in TRAIN_DELAYS
                            entries[key] = {}
                            jobs.append((starts[key[0]], path, row["delay"], out))
            for r in run.map(regenerate, jobs):
                if r is None:
                    raise RuntimeError("A previously verified training win failed in replay")
                entries[r["course"], r["delay"]] = dict(r, folder=str(out))
            rows = list(entries.values())
            write_json(out / "base.json", rows)
        with run.stage("Cross-play only training delays"):
            jobs = [
                run.submit(vary, level, [r for r in rows if r["course"] == name], out) for name, level in starts.items()
            ]
            points = []
            # Preserve the original completion order because it determines the order of gradients.
            order = read(PLANS / "search.json")["timing_order"]
            if sorted(order) != list(range(len(jobs))):
                raise ValueError("Training order must cover the entire catalog")
            for i, index in enumerate(order, 1):
                result = jobs[index].result()
                rows.extend(result.pop("new"))
                points.append(result)
                if i % 10 == 0 or i == len(jobs):
                    print(i, len(rows), sum(p["attempts"] for p in points), flush=True)
                    write_json(out / "catalog.json", rows)
                    run.log()
            write_json(out / "results.json", points)
        print("Training successes", Counter(r["delay"] for r in rows), flush=True)
    finally:
        run.close()


if __name__ == "__main__":
    main()
