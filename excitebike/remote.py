"""Read self-play throughput over the private network using only the Python standard library."""

from __future__ import annotations

import argparse
import json
from http.client import HTTPException

from mario_rl.transport import Endpoint
from mario_rl.transport import connection
from mario_rl.transport import connection_args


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
