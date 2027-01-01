"""Verify complete, unperturbed paths. Retain the winning policy's choices before adding new routes."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from evaluate_frozen import network
from recipe_io import read

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.collect import Start
from smb3.episode import play_inputs
from smb3.evaluate import greedy
from smb3.game import FRAME_SKIP
from smb3.game import Console
from smb3.game import rom_path
from smb3.overworld import finish
from smb3.pretrain import catalog
from smb3.scenarios import CHECK
from smb3.scenarios import TRAIN_DELAYS


@torch.inference_mode()
def regenerate(start: Start, checkpoint: Path, delay: int, out: Path) -> dict | None:
    game = Console(render=True)
    game.planner = None
    game.load(start.state)
    pads = bytearray()
    net = network(checkpoint)

    class Recorder:
        def action(self, state: bytes) -> int:
            pad = net.action(state)
            pads.extend([pad] * FRAME_SKIP)
            return pad

    result = greedy(game, start.course, Recorder(), delay=delay, limit=12000)
    if result["result"] != "WIN":
        return None
    inputs = bytes(pads[: result["frames"]])
    return replay(start, inputs, delay, str(checkpoint), out)


def replay(start: Start, actions: bytes, delay: int, source: str, out: Path) -> dict:
    game = Console(render=True)
    game.planner = None
    game.load(start.state)
    assert game.hold(0, delay) == delay
    live = play_inputs(game, actions)
    won, extra = finish(game, start.course)
    assert won, (start.course.name, source)
    file = out / f"{start.course.name}.{delay}"
    Path(str(file) + ".samples").write_bytes(live)
    Path(str(file) + ".buttons").write_bytes(actions)
    return dict(
        course=start.course.name,
        delay=delay,
        frames=len(actions),
        transition=len(extra),
        source=source,
        digest=start.digest,
    )


def remember(run: Run, levels: dict[str, Start], actors: list[Path]) -> dict[tuple[str, int], dict]:
    rows = {}
    additional = tuple(d for d in TRAIN_DELAYS if d not in CHECK)
    for i, checkpoint in enumerate(actors):
        delays = CHECK if i else (*CHECK, *additional)
        order = [(s, checkpoint, d, run.out) for d in delays for name, s in levels.items() if (name, d) not in rows]
        with run.stage(f"Greedy wins from {checkpoint}"):
            for row in run.map(regenerate, order):
                if row is not None:
                    rows[row["course"], row["delay"]] = row
        print(len(rows), "successful starts", flush=True)
    return rows


def add_search(levels: dict[str, Start], rows: dict[tuple[str, int], dict], folders: list[Path], out: Path) -> None:
    candidates = [p for d in folders for p in d.glob("*.buttons")]
    for path in sorted(candidates, key=lambda p: (p.stat().st_size, str(p))):
        name = path.name.partition(".")[0]
        if (name, 0) not in rows:
            rows[name, 0] = replay(levels[name], path.read_bytes(), 0, str(path), out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("verified"))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--actors", nargs="+", type=Path)
    parser.add_argument("sources", nargs="*", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True)
    catalog_file = out / "catalog.json"
    if bool(args.actors) == catalog_file.exists():
        parser.error("Provide the actors only on the first pass")
    run = Run(out, args.workers, rom_path, monitor=True)
    try:
        levels = {s.course.name: s for s in catalog(Path("../beam300-data"))}
        if args.actors:
            rows = remember(run, levels, args.actors)
        else:
            rows = {(r["course"], r["delay"]): r for r in read(catalog_file)}
        with run.stage("Verified search winners"):
            add_search(levels, rows, args.sources, out)
            remaining = sorted(name for name in levels if (name, 0) not in rows)
            print(len(levels) - len(remaining), "/", len(levels), "courses", len(rows), "starts", flush=True)
            write_json(catalog_file, list(rows.values()))
            write_json(out / "remaining.json", remaining)
    finally:
        run.close()


if __name__ == "__main__":
    main()
