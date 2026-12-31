"""Run a self-play coordinator or join it over a private, encrypted network."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import socket
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import wait
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from threading import Thread

from mario_rl.runtime import Run
from mario_rl.runtime import cores

from .checkpoint import WEIGHTS
from .checkpoint import ActorSource
from .checkpoint import shared_actor
from .coordinator import PARTS
from .coordinator import Round
from .game import rom_path
from .remote import Endpoint
from .remote import connection
from .remote import connection_args
from .riding import FULL_SEARCH
from .riding import Lookahead
from .riding import episode

MAX_MESSAGE = 64 * 1024 * 1024


class Request(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        if not secrets.compare_digest(self.headers.get("Authorization", ""), self.server.auth):
            self.send_error(403)
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= MAX_MESSAGE:
                raise ValueError("Invalid request size")
            packet = self.rfile.read(length)
            header, sep, data = packet.partition(b"\n")
            if not sep or len(packet) != length:
                raise ValueError("Truncated request")
            args = json.loads(header)
            # Read uploads concurrently. Each assignment and refund is still atomic.
            with self.server.dispatch_lock:
                result = self.server.dispatch(self.path, args, data)
            body = result if isinstance(result, bytes) else json.dumps(result, allow_nan=False).encode()
        except (ValueError, KeyError, TypeError) as error:
            print(f"Invalid {self.path} request: {error}", flush=True)
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], auth: str) -> None:
        self.auth = auth
        self.dispatch_lock = Lock()
        self.run: Round | None = None
        super().__init__(address, Request)

    def dispatch(self, path: str, fields: dict, data: bytes) -> dict | bool | bytes:
        run = self.run
        match path:
            case "/status":
                return run.status() if run else {"stage": "waiting"}
            case "/join":
                if run is None or run.finished:
                    return {"wait": run is None or not run.last}
                return {"actor": run.join(**fields), "search": run.config.get("search")}
            case "/poll" if run:
                if fields["owner"] not in run.workers:
                    return {"done": True, "more": True}
                return run.poll(**fields)
            case "/submit" if run:
                return run.submit(**fields, data=data)
            case _ if run and path.removeprefix("/") in WEIGHTS:
                return run.weights[path.removeprefix("/")]
            case _:
                raise ValueError("Invalid request")

    def get_request(self) -> tuple[socket.socket, tuple]:
        sock, client = super().get_request()
        sock.settimeout(15)
        return sock, client

    @contextmanager
    def online(self) -> Iterator[Server]:
        with self:
            thread = Thread(target=self.serve_forever, kwargs=dict(poll_interval=0.1), daemon=True)
            thread.start()
            print(f"Ready on {self.server_address[0]}:{self.server_address[1]}", flush=True)
            try:
                yield self
            finally:
                self.shutdown()
                thread.join()

    def collect(self, current: Round, local: Run | None = None) -> None:
        self.run = current
        if local is not None:
            with TemporaryDirectory(dir=local.out) as temp, local.stage(f"{current.folder.name} local self-play"):
                Client(self.server_address, self.auth).work(local, Path(temp))
        current.collected.wait()
        # The final poll includes native frames and CPU time from the last episode.
        current.drained.wait(timeout=10)
        current.report()


class Client(Endpoint):
    def work(self, run: Run, folder: Path, *, wait_for_round: bool = False) -> bool:
        owner = secrets.token_hex(16)
        while True:
            status = json.loads(self.post("join", owner=owner, name=socket.gethostname(), slots=run.workers))
            if "actor" in status:
                break
            if not wait_for_round or not status["wait"]:
                return False
            time.sleep(0.25)
        digest = status["actor"]
        search = status.get("search")
        plan = Lookahead(search["depth"], tuple(search["deep_finals"])) if search else FULL_SEARCH
        cpu = run.total_cpu
        native, rendered = map(int, run.meter[:2])
        for name in WEIGHTS:
            weights = self.post(name)
            if hashlib.sha256(weights).hexdigest() != digest[name]:
                raise ValueError(f"Different weights for {name}")
            (folder / name).write_bytes(weights)
        print(f"Joined {self.address[0]} with {run.workers} workers, verified both checkpoints", flush=True)
        with shared_actor(folder) as checkpoint:
            return self._poll(run, folder, checkpoint, owner, cpu, native, rendered, plan)

    def _poll(
        self,
        run: Run,
        folder: Path,
        checkpoint: ActorSource,
        owner: str,
        cpu: float,
        native: int,
        rendered: int,
        plan: Lookahead,
    ) -> bool:
        pending = {}
        accepted = frames = 0
        while True:
            batch = json.loads(
                self.post(
                    "poll",
                    owner=owner,
                    running=list(pending.values()),
                    cpu_seconds=run.total_cpu - cpu,
                    native_frames=int(run.meter[0]) - native,
                    rendered=int(run.meter[1]) - rendered,
                )
            )
            if batch["done"]:
                if pending:
                    for task in pending:
                        task.cancel()
                    wait(pending)
                print(f"Complete. Contributed {accepted:,} episodes, {frames:,} live frames", flush=True)
                return batch["more"]
            for ticket, args in batch["jobs"].items():
                if len(ticket) != 32 or not ticket.isalnum():
                    raise ValueError("Invalid lease")
                dest = folder / ticket
                for part in PARTS:
                    (dest / part).mkdir(parents=True)
                pending[run.submit(episode, checkpoint, dest, *args, plan)] = ticket
            if not pending:
                time.sleep(0.1)
                continue
            ready, _ = wait(pending, timeout=0.1 if len(pending) < run.workers else 2, return_when=FIRST_COMPLETED)
            for future in ready:
                ticket = pending.pop(future)
                rows = future.result()
                dest = folder / ticket
                paths = [dest / part / row["file"] for row in rows for part in PARTS]
                blobs = [p.read_bytes() for p in paths]
                if json.loads(
                    self.post(
                        "submit", b"".join(blobs), owner=owner, ticket=ticket, rows=rows, sizes=list(map(len, blobs))
                    )
                ):
                    accepted += 1
                    frames += sum(r["frames"] for r in rows)
                    if accepted % 16 == 1:
                        print(f"{accepted:,} episodes   {frames:,} live frames   {run.elapsed:.1f}s", flush=True)
                for path in paths:
                    path.unlink()
                for part in PARTS:
                    (dest / part).rmdir()
                dest.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    serve = modes.add_parser("serve")
    join = modes.add_parser("join")
    for cmd in (serve, join):
        cmd.add_argument("host", help="Coordinator's Tailscale IP or private hostname")
        connection_args(cmd)
    serve.add_argument("--out", type=Path, required=True)
    serve.add_argument("--frames", type=int, default=10_000_000)
    serve.add_argument("--seed", type=int, default=10001)
    serve.add_argument("--actor", type=Path, required=True)
    serve.add_argument("--rehearse", action="store_true")
    join.add_argument("--workers", type=int, default=cores())
    join.add_argument("--out", type=Path, default=Path("build/bike-worker"))
    args = parser.parse_args()
    address, auth = connection(args.host, args.port, args.key_file)
    if args.mode == "serve":
        current = Round(args.actor, args.out, args.frames, args.seed, args.rehearse)
        with Server(address, auth).online() as server:
            server.collect(current)
    else:
        # The forkserver imports torch after this. Near-tied steering scores otherwise differ on AMD and Intel.
        os.environ["MKL_CBWR"] = "COMPATIBLE"
        args.out.mkdir(parents=True, exist_ok=True)
        run = Run(args.out, args.workers, rom_path)
        try:
            client = Client(address, auth)
            more = True
            while more:
                with TemporaryDirectory(dir=args.out) as temp, run.stage("Self-play worker"):
                    more = client.work(run, Path(temp), wait_for_round=True)
        finally:
            run.close()


if __name__ == "__main__":
    main()
