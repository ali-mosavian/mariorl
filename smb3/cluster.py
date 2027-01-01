"""Join an SMB3 search run over a private network. Every host replays the same start catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import socket
import time
from concurrent.futures import Future
from functools import lru_cache
from pathlib import Path

from mario_rl import workers
from mario_rl.runtime import Run
from mario_rl.runtime import cores
from mario_rl.transport import Endpoint
from mario_rl.transport import PrivateServer
from mario_rl.transport import connection
from mario_rl.transport import connection_args

from .collect import Start
from .collect import Trial
from .collect import collect
from .coordinator import Round
from .game import rom_path
from .policy import actor
from .teacher import starts

type Episode = tuple[dict, bytes]


def play(checkpoint: Path, level: Start, trial: Trial) -> Episode:
    return collect(level, trial, actor(checkpoint))


@lru_cache(maxsize=1)
def replay(folder: Path) -> list[Start]:
    return starts(folder)


class Client(Endpoint):
    def download(self, names: tuple[str, ...], assets: dict, out: Path) -> Path:
        identity = "".join(assets[name] for name in names).encode()
        destination = out / hashlib.sha256(identity).hexdigest()
        destination.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = destination / name
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == assets[name]:
                continue
            data = self.post(name)
            if hashlib.sha256(data).hexdigest() != assets[name]:
                raise ValueError(f"Different content for {name}")
            path.write_bytes(data)
        return destination

    def work(self, run: Run, *, local: Round | None = None) -> bool:
        owner = secrets.token_hex(16)
        while True:
            status = json.loads(self.post("join", owner=owner, name=socket.gethostname(), slots=run.workers))
            if "assets" in status:
                break
            if local or not status["wait"]:
                return False
            time.sleep(0.5)
        initial = workers.Counters.read(run)
        cache = run.out / "workers"
        assets = status["assets"]
        levels = local.levels if local else replay(self.download(("catalog.json", "campaign.bin"), assets, cache))
        checkpoint = self.download(("policy.pt",), assets, cache) / "policy.pt"
        print(f"Joined {self.address[0]} with {run.workers} workers, verified {len(levels)} starts", flush=True)

        def schedule(ticket: str, args: list) -> Future[Episode]:
            index, trial = args
            return run.submit(play, checkpoint, levels[index], Trial(**trial))

        def upload(ticket: str, result: Episode) -> int:
            row, data = result
            accepted = json.loads(self.post("submit", data, owner=owner, ticket=ticket, row=row))
            return row["frames"] if accepted else 0

        return workers.work(self, run, owner, initial, schedule, upload)


class Server(PrivateServer):
    current: Round | None = None

    def dispatch(self, path: str, fields: dict, data: bytes) -> dict | bool | bytes:
        current = self.current
        match path:
            case "/status":
                return current.status() if current else {"stage": "waiting"}
            case "/join":
                if current is None or current.elapsed:
                    return {"wait": current is None or not current.last}
                return {"assets": current.join(**fields)}
            case "/poll" if current:
                return current.poll(**fields)
            case "/submit" if current:
                return current.submit(**fields, data=data)
            case _ if current and path.removeprefix("/") in current.assets:
                return current.assets[path.removeprefix("/")]
            case _:
                raise ValueError("Invalid request")

    def collect(self, current: Round, run: Run) -> None:
        with self.dispatch_lock:
            self.current = current
        Client(self.server_address, self.auth).work(run, local=current)
        current.drained.wait(timeout=10)
        with self.dispatch_lock:
            current.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", help="Private hostname or Tailscale address")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=cores())
    connection_args(parser)
    args = parser.parse_args()
    client = Client(*connection(args.host, args.port, args.key_file))
    args.out.mkdir(parents=True)
    run = Run(args.out, args.workers, rom_path)
    try:
        more = True
        while more:
            with run.stage("Self-play worker"):
                more = client.work(run)
    finally:
        run.close()


if __name__ == "__main__":
    main()
