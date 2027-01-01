"""Join guided search on a private network. Workers keep consoles warm across value updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from dataclasses import asdict
from pathlib import Path
from threading import Event

from batches import assignment
from episodes import compact
from recipe_io import PLANS
from recipe_io import read
from sweeps import check_trial
from sweeps import play_trial

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from mario_rl.transport import PrivateServer
from mario_rl.transport import connection
from mario_rl.transport import connection_args
from smb3.atlas import starts
from smb3.cluster import Client
from smb3.collect import Start
from smb3.game import Console
from smb3.game import rom_path
from smb3.metrics import scores
from smb3.survey import Settings
from smb3.survey import sample


def signature(levels: list[Start]) -> str:
    return hashlib.sha256("".join(s.digest for s in levels).encode()).hexdigest()


def send(client: Client, folder: Path, role: str, round_id: int, index: int, result: dict) -> None:
    payload = bytearray()
    for row in result["rows"]:
        data = (folder / "traces" / f"{row['index']}.z").read_bytes()
        row["bytes"] = len(data)
        payload.extend(data)
    if not json.loads(client.post("upload", payload, role=role, round_id=round_id, index=index, result=result)):
        raise RuntimeError(f"Upload rejected for {role}/{index}")


def collect(run: Run, client: Client, role: str, levels: list[Start], plan: dict) -> None:
    round_id = plan["round_id"]
    folder = run.out / f"batch-{round_id:02}"
    (folder / "traces").mkdir(parents=True)
    write_json(folder / "plan.json", plan)
    checkpoint = client.download(("policy.pt",), plan["assets"], run.out / "actors") / "policy.pt"
    before, rendered = map(int, run.meter[:2])
    settings = Settings(**plan["settings"])
    with run.stage(f"Self-play {round_id}"), ThreadPoolExecutor(4) as uploads:
        futures = {}
        for key, task in plan["tasks"]:
            if isinstance(task, dict):
                job = run.submit(play_trial, levels[key % len(levels)], key, task, settings, folder, checkpoint)
            else:
                job = run.submit(sample, levels[key], key, task, settings, folder, b"", checkpoint)
            futures[job] = key
        replies = []
        for future in as_completed(futures):
            replies.append(uploads.submit(send, client, folder, role, round_id, futures[future], future.result()))
        for task in replies:
            task.result()
    counters = dict(
        frames=int(run.meter[0]) - before, rendered=int(run.meter[1]) - rendered, actor=plan["assets"]["policy.pt"]
    )
    if not json.loads(client.post("done", role=role, round_id=round_id, stats=counters)):
        raise RuntimeError(f"Batch {round_id} rejected")


def worker(client: Client, role: str, run: Run) -> None:
    if not Console().env.jit_active:
        raise RuntimeError("The search worker requires a JIT build")
    finished = -1
    setup = 0
    while True:
        if finished in (-1, 0):
            before = int(run.meter[0])
            levels = starts()
            setup = int(run.meter[0]) - before
            fingerprint = signature(levels)
        while True:
            plan = json.loads(client.post("plan", role=role, setup=setup, signature=fingerprint, finished=finished))
            if not plan.get("wait"):
                break
            time.sleep(0.5)
        if plan.get("done"):
            return
        collect(run, client, role, levels, plan)
        finished = plan["round_id"]
        if plan["last"]:
            return


def decode(rows: list[dict], data: bytes, index: int, settings: Settings, name: str) -> list[tuple[int, bytes]]:
    records = []
    offset = 0
    for turn, row in enumerate(rows):
        key = turn * settings.courses + index
        if row["index"] != key or row["seed"] != settings.seed + key or row["course"] != name:
            raise ValueError("Mismatched episode identifier")
        size = row["bytes"]
        if size <= 0 or offset + size > len(data):
            raise ValueError("Incorrect trace length")
        records.append((key, data[offset : offset + size]))
        offset += size
    if offset != len(data):
        raise ValueError("Unexpected trailing data")
    return records


class Hub(PrivateServer):
    def __init__(self, address: tuple[str, int], auth: str, schedule: dict, levels: list[Start], last: int) -> None:
        super().__init__(address, auth)
        self.schedule = schedule
        self.names = [s.course.name for s in levels]
        self.signature = signature(levels)
        self.last = last
        self.arrived = Event()
        self.collected = Event()
        self.finished = Event()
        self.setup = {}
        self.round_id = -1
        self.done = {}
        self.reports = {}
        self.model = b""

    def begin(
        self, round_id: int, folder: Path, path: Path, allocation: tuple[Settings, None, dict] | None = None
    ) -> None:
        if not self.arrived.wait(timeout=900):
            raise TimeoutError("Missing worker registration")
        with self.dispatch_lock:
            self.collected.clear()
            # Workers rebuild their start catalog on joining and after the initial collection.
            self.startup = sum(self.setup.values()) if self.round_id in (-1, 0) else 0
            self.round_id = round_id
            self.done = {}
            self.reports = {}
            self.model = path.read_bytes()
            self.actor = hashlib.sha256(self.model).hexdigest()
            self.settings, self.frames, self.assigned = allocation or assignment(
                self.schedule, round_id, len(self.names), self.startup
            )
            self.folder = folder
            (folder / "traces").mkdir(parents=True)
            self.started = time.monotonic()
            write_json(
                folder / "plan.json",
                dict(
                    turn=round_id,
                    sha256=self.actor,
                    actor_sha256=self.actor,
                    tasks=self.assigned,
                    setup=self.startup,
                    settings=asdict(self.settings),
                ),
            )
            print(f"Self-play batch {round_id} with actor {self.actor[:12]}", flush=True)

    def store(self, role: str, index: int, result: dict, data: bytes) -> bool:
        task = dict(self.assigned[role]).get(index)
        name = self.names[index % len(self.names)]
        if task is None or name != result["course"]:
            raise ValueError("Wrong task or course")
        if isinstance(task, dict):
            check_trial(task, result)
        elif task != result["used"]:
            raise ValueError("Wrong frame budget")
        if index in self.reports:
            return self.reports[index] == result
        if sum(r["used"] for r in result["rows"]) > result["used"]:
            raise ValueError("Episode budget exceeded")
        records = decode(result["rows"], data, index, self.settings, name)
        for key, payload in records:
            (self.folder / "traces" / f"{key}.z").write_bytes(payload)
        self.reports[index] = result
        return True

    def dispatch(self, path: str, fields: dict, data: bytes) -> dict | bytes | bool:
        if path == "/policy.pt":
            return self.model
        role = fields["role"]
        if role not in self.schedule["roles"]:
            raise ValueError("Invalid worker role")
        if path == "/plan":
            if self.finished.is_set():
                return dict(done=True)
            if fields["signature"] != self.signature:
                raise ValueError("Start catalogs disagree")
            self.setup[role] = fields["setup"]
            if len(self.setup) == len(self.schedule["roles"]):
                self.arrived.set()
            if self.round_id <= fields["finished"] or role in self.done:
                return dict(wait=True)
            return dict(
                round_id=self.round_id,
                last=self.round_id == self.last and self.frames is not None,
                tasks=self.assigned[role],
                assets={"policy.pt": self.actor},
                settings=asdict(self.settings),
            )
        if self.round_id != fields["round_id"]:
            raise ValueError("Expired batch")
        if path == "/upload":
            return self.store(role, fields["index"], fields["result"], data)
        if path == "/done":
            stats = fields["stats"]
            reports = [self.reports[i] for i, _ in self.assigned[role]]
            if stats["actor"] != self.actor or stats["frames"] != sum(r["used"] for r in reports):
                raise ValueError("Actor or physical frame count mismatch")
            if stats["rendered"] != sum(r["rendered"] for r in reports):
                raise ValueError("Render count mismatch")
            self.done[role] = stats
            if len(self.done) == len(self.assigned):
                self.collected.set()
            return True
        raise ValueError("Unknown request")

    def complete(self) -> dict:
        if not self.collected.wait(timeout=1200):
            raise TimeoutError(f"Waiting for {self.assigned.keys() - self.done.keys()}")
        with self.dispatch_lock:
            elapsed = time.monotonic() - self.started
            total = self.startup + sum(r["frames"] for r in self.done.values())
            if self.frames is not None and total != self.frames:
                raise ValueError("Emulator frame count mismatch")
            rows = [r for _, job in sorted(self.reports.items()) for r in job["rows"]]
            played = [r for r in rows if not r["interrupted"]]
            counts = Counter()
            for row in rows:
                counts.update(row["counts"])
            if not all(counts[k] for k in ("values", "policy", "explore")) or counts["rewinds"]:
                raise RuntimeError("Missing guided exploration or unexpected rewind in live decisions")
            if self.round_id == 0:
                compact(self.folder, rows)
            write_json(self.folder / "episodes.json", rows)
            stats = dict(
                turn=self.round_id,
                frames=total,
                startup=self.startup,
                hosts=self.done,
                counts=dict(counts),
                visits=sum(r["visits"] for r in rows),
                live=sum(r["frames"] for r in played),
                rendered=sum(r["rendered"] for r in self.done.values()),
                seconds=elapsed,
                fps=total / elapsed,
                starts=len(self.reports),
                played=len(played),
                metrics=scores(played),
            )
            write_json(self.folder / "results.json", stats)
            print(
                f"{total:,} frames, {stats['fps']:,.0f} fps, {stats['metrics']['wins']}/{len(played)} wins", flush=True
            )
            return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    connection_args(parser)
    parser.add_argument("--host", required=True)
    parser.add_argument("--role", choices=read(PLANS / "batches.json")["roles"], required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path, monitor=True)
    try:
        worker(Client(*connection(args.host, args.port, args.key_file)), args.role, run)
    finally:
        run.close()


if __name__ == "__main__":
    main()
