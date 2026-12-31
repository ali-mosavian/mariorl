"""Read self-play throughput over the private network using only the Python standard library."""

from __future__ import annotations

import argparse
import json
import socket
import time
from dataclasses import dataclass
from dataclasses import field
from http.client import HTTPConnection
from http.client import HTTPException
from ipaddress import ip_address
from ipaddress import ip_network
from pathlib import Path


@dataclass(slots=True)
class Endpoint:
    address: tuple[str, int]
    auth: str = field(repr=False)

    def post(self, path: str, data: bytes = b"", **fields: object) -> bytes:
        body = json.dumps(fields, allow_nan=False).encode() + b"\n" + data
        for attempt in range(8):
            conn = HTTPConnection(*self.address, timeout=15)
            try:
                conn.request("POST", "/" + path, body, {"Authorization": self.auth})
                reply = conn.getresponse()
                if reply.status != 200:
                    raise RuntimeError(f"{path} rejected by coordinator ({reply.status})")
                return reply.read()
            except (OSError, HTTPException):
                if attempt == 7:
                    raise
                time.sleep(min(2**attempt, 5))
            finally:
                conn.close()
        raise RuntimeError("Coordinator unreachable")


def connection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", type=int, default=27462)
    parser.add_argument("--key-file", type=Path, default=Path.home() / ".config/mariorl/cluster.key")


def connection(host: str, port: int, key_file: Path) -> tuple[tuple[str, int], str]:
    secret = key_file.read_text().strip()
    if len(secret) < 32 or not secret.isalnum() or not secret.isascii():
        raise ValueError("Use a shared random hex key with at least 32 characters")
    ip = ip_address(socket.gethostbyname(host))
    if ip.is_unspecified or not (ip.is_private or ip in ip_network("100.64.0.0/10")):
        raise ValueError("Use a private network address")
    return (str(ip), port), "Bearer " + secret


def format_status(info: dict) -> str:
    if info["stage"] == "waiting":
        return "Waiting for self-play"
    lines = [
        f"{info['round']}   {info['live_frames']:,}/{info['budget']:,} live frames   {info['wall_seconds']:.1f}s",
        f"{info['fps']:,.0f} live frames/s   {info['native_fps']:,.0f} emulator frames/s   "
        f"{info['simulations_per_second']:,.0f} MCTS simulations/s",
    ]
    lines.extend(
        f"{w['name']}   {w['slots']} workers   {w['frames']:,} live frames   {w['fps']:,.0f} live frames/s"
        for w in info["hosts"]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    connection_args(parser)
    args = parser.parse_args()
    try:
        server = Endpoint(*connection(args.host, args.port, args.key_file))
        print(format_status(json.loads(server.post("status"))))
    except (OSError, ValueError, RuntimeError, HTTPException) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
