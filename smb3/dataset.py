"""Validate and combine complete survey shards without replaying or duplicating a rollout."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from collections import defaultdict
from pathlib import Path

import numpy as np

from mario_rl.outcomes import Result
from mario_rl.runtime import write_json

from .collect import buttons
from .game import FRAME_SKIP
from .moves import CHUNK
from .survey import partition
from .targets import read_trace


def prioritize(rows: list[dict]) -> None:
    seen = set()
    for row in sorted(rows, key=lambda r: (r["delay"], r["frames"], r["index"])):
        if row["result"] == Result.WIN.name and not row.get("changed") and row["course"] not in seen:
            row["primary"] = True
            seen.add(row["course"])


def load(folder: Path, name: str) -> dict | list[dict]:
    return json.loads((folder / f"{name}.json").read_text())


def verify(shards: list[Path], catalog: list[dict]) -> list[dict]:
    plan = load(shards[0], "plan")
    setup, shares = plan["setup"], plan["shares"]
    names = [entry["name"] for entry in catalog]
    parts = partition(plan["frames"] - setup * len(shares), [plan["weights"][name] for name in names], shares)
    reports = {}
    for folder in shards:
        if load(folder, "plan") != plan or load(folder, "catalog") != catalog:
            raise ValueError(f"Incompatible survey data in {folder}")
        shard = load(folder, "shard")
        timing = load(folder, "timing")
        index = shard["shard"]
        if index in reports or index not in range(len(parts)):
            raise ValueError(f"Unexpected or duplicate shard {index}")
        expected = {names[i]: n for i, n in parts[index]}
        measured = {k: v["used"] for k, v in shard["jobs"].items()}
        rendered = sum(v["rendered"] for v in shard["jobs"].values())
        if measured != expected or timing["frames"] != setup + sum(expected.values()) or timing["rendered"] != rendered:
            raise ValueError(f"Inconsistent frame counts in {folder}")
        reports[index] = dict(host=shard["host"], shard=index, **timing)
    if len(reports) != len(parts):
        raise ValueError("Missing survey shard")
    return [reports[i] for i in range(len(parts))]


def distances(states: np.ndarray) -> np.ndarray:
    x = states[:, 0].astype(int) * 16 + states[:, 1] % 16
    width = (states[:, 16].astype(int) // 16 + 1) * 256
    return np.where((x < width) & ~states[:, 13:15].any(axis=1), x, -1)


def openings(folder: Path, rows: list[dict], clears: Counter) -> dict[str, str]:
    # Resume before the furthest point, while there is still time to change the approach.
    best: dict[str, tuple[int, bytes]] = {}
    for row in rows:
        name = row["course"]
        if clears[name] or row["delay"] or not row["frames"] or row["result"] != Result.CUTOFF.name:
            continue
        live = read_trace(folder, row).live
        x = distances(live["state"])
        peak = int(np.argmax(x))
        end = max(0, peak - 6 * CHUNK)
        if end and (name not in best or x[peak] > best[name][0]):
            best[name] = int(x[peak]), buttons(live[:end])
    return {name: pads.hex() for name, (_, pads) in best.items() if len(pads) % FRAME_SKIP == 0}


def window_totals(hosts: list[dict]) -> dict:
    config = {k: hosts[0][k] for k in ("start", "seconds", "setup", "slots", "settings")}
    slots = []
    for host in hosts:
        if any(host[k] != value for k, value in config.items()):
            raise ValueError("Mismatched collection windows")
        reports = host["reports"]
        assigned = range(host["offset"], host["offset"] + host["workers"])
        if sorted(r["slot"] for r in reports) != list(assigned):
            raise ValueError("Worker assignments differ from the start configuration")
        if any(sum(r[k] for r in reports) != host[k] for k in ("frames", "rendered")):
            raise ValueError("Host and task meters disagree")
        slots.extend(assigned)
    if sorted(slots) != list(range(config["slots"])):
        raise ValueError("Incomplete or repeated worker slots")
    frames = sum(h["frames"] for h in hosts)
    return dict(**config, hosts=hosts, frames=frames, fps=frames / config["seconds"])


def manifest(folder: Path) -> dict:
    return load(folder, "window" if (folder / "window.json").exists() else "plan")


def merge(folders: list[Path], out: Path) -> None:
    catalog = load(folders[0], "catalog")
    groups = defaultdict(list)
    for folder in folders:
        if load(folder, "catalog") != catalog:
            raise ValueError("Mismatched starting positions")
        groups[manifest(folder)["settings"]["seed"]].append(folder)
    plans = []
    episodes = []
    seeds = set()
    for seed, shards in sorted(groups.items()):
        plan = manifest(shards[0])
        timed = "seconds" in plan
        if timed:
            plans.append(window_totals([manifest(folder) for folder in shards]))
        else:
            plans.append(dict(**plan, hosts=verify(shards, catalog)))
        wave = []
        for folder in shards:
            if timed:
                host = manifest(folder)
                timing = load(folder, "timing")
                if host["frames"] + host["setup"] != timing["frames"] or host["rendered"] != timing["rendered"]:
                    raise ValueError("Window does not match the physical frame meter")
                jobs = {r["slot"]: r["frames"] for r in host["reports"]}
            else:
                jobs = {k: v["used"] for k, v in load(folder, "shard")["jobs"].items()}
            charged = Counter()
            for row in load(folder, "episodes"):
                key = row["index"]
                owner = key % plan["slots"] if timed else row["course"]
                if row["seed"] != key + seed or row["seed"] in seeds or owner not in jobs:
                    raise ValueError(f"Incorrect or repeated trial {key} in {folder}")
                seeds.add(row["seed"])
                charged[owner] += row["used"]
                if charged[owner] > jobs[owner]:
                    raise ValueError("Episode exceeds course budget")
                wave.append((folder / "traces" / f"{key}.z", row))
        episodes.extend(sorted(wave, key=lambda pair: pair[1]["index"]))
    traces = out / "traces"
    traces.mkdir(parents=True)
    rows = []
    for index, (source, row) in enumerate(episodes):
        shutil.copyfile(source, traces / f"{index}.z")
        rows.append(dict(row, index=index))
    prioritize(rows)
    wins = [row for row in rows if row["result"] == Result.WIN.name]
    clears = Counter(row["course"] for row in wins)
    summary = dict(
        frames=sum(p["frames"] for p in plans),
        rendered=sum(h["rendered"] for p in plans for h in p["hosts"]),
        setups=sum(p["setup"] * len(p["hosts"]) for p in plans if "seconds" not in p),
        before_window=sum(p["setup"] * len(p["hosts"]) for p in plans if "seconds" in p),
        visits=sum(r["visits"] for r in rows),
        wins=len(wins),
        clears={c["name"]: clears[c["name"]] for c in catalog},
        plans=plans,
    )
    write_json(out / "catalog.json", catalog)
    write_json(out / "weights.json", {name: int(not count) for name, count in summary["clears"].items()})
    write_json(out / "openings.json", openings(out, rows, clears))
    write_json(out / "episodes.json", rows)
    write_json(out / "summary.json", summary)
    print(f"{summary['frames']:,} emulator frames, {len(wins)} verified wins on {len(clears)}/{len(catalog)} courses")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    merge(args.shards, args.out)


if __name__ == "__main__":
    main()
