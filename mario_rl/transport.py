"""Authenticated private-network transport shared by self-play workers."""

from __future__ import annotations

import argparse
import json
import secrets
import socket
import time
from abc import ABC
from abc import abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
from http.client import HTTPConnection
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from ipaddress import ip_address
from ipaddress import ip_network
from pathlib import Path
from threading import Lock
from threading import Thread
from typing import Self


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


class PrivateServer(ThreadingHTTPServer, ABC):
    def __init__(self, address: tuple[str, int], auth: str) -> None:
        self.auth = auth
        self.dispatch_lock = Lock()
        super().__init__(address, Request)

    @abstractmethod
    def dispatch(self, path: str, fields: dict, data: bytes) -> dict | bool | bytes:
        raise NotImplementedError

    def get_request(self) -> tuple[socket.socket, tuple]:
        sock, client = super().get_request()
        sock.settimeout(15)
        return sock, client

    @contextmanager
    def online(self) -> Iterator[Self]:
        with self:
            thread = Thread(target=self.serve_forever, kwargs=dict(poll_interval=0.1), daemon=True)
            thread.start()
            print(f"Ready on {self.server_address[0]}:{self.server_address[1]}", flush=True)
            try:
                yield self
            finally:
                self.shutdown()
                thread.join()
