"""Keep a verified first-place route per start, replacing it only as a complete sequence of races."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mario_rl.runtime import write_json

from .game import COURSES
from .game import buttons
from .policy import observe


def initial(source: Path, baseline: Path) -> dict:
    by_input = {}
    for path in sorted((source / "demos").glob("*-0-*.npz")):
        with np.load(path) as demo:
            if int(demo["rank"]) != 1:
                continue
            sequence = b"".join(buttons(tuple(a)) for a in demo["actions"].tolist())
            # The last 16-frame action stops on the exact frame the bike crosses the line.
            by_input[(path.name[:2], path.stem.split("-")[-1])] = (path.name, sequence)
    standard = json.loads((baseline / "standard.json").read_text())
    campaigns = json.loads((baseline / "campaigns.json").read_text())
    routes = {}
    for m, t in COURSES:
        rows = (
            [r for r in campaigns if r["mode"] == m]
            if t == 1
            else [r for r in standard if (r["mode"], r["track"]) == (m, t)]
        )
        if len(rows) != (6 if t == 1 else 2) or not all(r["rank"] == 1 for r in rows):
            raise ValueError(f"Missing original firsts on {m}{t}")
        for i, row in enumerate(rows):
            course = f"{m}{row['track']}"
            for (name, kind), (file, seq) in by_input.items():
                if name == course and (kind == row["race"] if i < 2 else kind not in ("challenge", "final")):
                    if hashlib.sha256(seq[: row["frames"]]).hexdigest() == row["inputs"]:
                        row["file"] = file
                        break
            else:
                raise ValueError(f"Expected a verified teacher sequence for {course}")
        routes[f"{m}{t}"] = route("teacher", rows)
    return routes


def route(origin: str, rows: list[dict]) -> dict:
    return dict(
        origin=origin,
        files=[r["file"] for r in rows],
        clean=sum(r["clean_first"] for r in rows),
        crashes=sum(r["crashes"] + r["overheats"] for r in rows),
        drops=sum(r["slowdowns"] for r in rows),
    )


def quality(record: dict) -> tuple[int, int, int]:
    return record["clean"], -record["crashes"], -record["drops"]


def examples(source: Path, out: Path, routes: dict) -> tuple[torch.Tensor, ...] | None:
    by_name = {}
    for record in routes.values():
        root = source if record["origin"] == "teacher" else out / record["origin"]
        for file in record["files"]:
            with np.load(root / "demos" / file) as demo:
                by_name[file] = demo["ram"], demo["actions"]
    ram, actions = (np.concatenate(part) for part in zip(*(by_name[k] for k in sorted(by_name)), strict=True))
    x, tiles = observe(ram, course=True)
    seen = {}
    for obs, road, (pad, steer) in zip(x.numpy(), tiles.numpy(), actions, strict=True):
        # The throttle network sees only the first three features. Both mappings must stay single-valued.
        if (
            seen.setdefault(obs[:3].tobytes(), pad) != pad
            or seen.setdefault(obs.tobytes() + road.tobytes(), steer) != steer
        ):
            return None
    return x, tiles, torch.from_numpy(actions).long()


def select(source: Path, folder: Path, previous: Path, device: torch.device) -> tuple[torch.Tensor, ...]:
    prior = previous / "routes.json"
    routes = json.loads(prior.read_text()) if prior.exists() else initial(source, folder.parent / "start")
    count = json.loads((folder / "collection.json").read_text()).get("rehearsal_starts", 0)
    for i in range(count):
        rows = json.loads((folder / "episodes" / f"{i:06}.json").read_text())
        m, t = COURSES[i % len(COURSES)]
        if len(rows) != (6 if t == 1 else 2) or any(
            row["rank"] != 1 or row["forced"] or row["explored"] or row["delay"] for row in rows
        ):
            continue
        key = f"{m}{t}"
        candidate = route(folder.name, rows)
        if quality(candidate) > quality(routes[key]):
            proposal = routes | {key: candidate}
            if examples(source, folder.parent, proposal) is not None:
                routes = proposal
    chosen = examples(source, folder.parent, routes)
    if chosen is None:
        raise ValueError("Conflicting standard actions")
    write_json(folder / "routes.json", routes)
    return tuple(part.to(device) for part in chosen)
