"""Evaluate the greedy actor with a single forward pass per decision and full rendering."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from mario_single_env.punchout import Outcome
from mario_single_env.punchout import moves
from mario_single_env.punchout import observe

from mario_rl.runtime import write_json

from .game import BOUTS
from .game import Match
from .game import console
from .game import enter
from .policy import Network


@torch.inference_mode()
def compete(match: Match, net: Network, *, mistake: int | None = None) -> None:
    while not match.finished:
        match.advance()
        if match.finished:
            break
        x = torch.from_numpy(np.frombuffer(observe(match.env), np.uint8).copy()).unsqueeze(0)
        action = int(net(x).argmax())
        if mistake == len(match.rows):
            action = (action + 1) % len(moves)
        match.act(action)


def play(net: Network, out: Path) -> dict:
    game = console(render=True)
    controls = bytearray()
    rows = []
    for opponent in range(BOUTS):
        controls.extend(enter(game, True))
        match = Match(game, render=True)
        if match.opponent != opponent or match.fight.round != 1:
            raise RuntimeError("The previous victory did not advance to the next opponent")
        compete(match, net)
        controls.extend(match.inputs)
        rows.append(match.summary())
        print(rows[-1], flush=True)
        if match.fight.outcome != Outcome.WON:
            break
    score = dict(
        wins=sum(r["result"] == "WON" for r in rows),
        frames=len(controls),
        decisions=sum(r["decisions"] for r in rows),
        sha256=hashlib.sha256(controls).hexdigest(),
        final=hashlib.sha256(game.save_state().tobytes()).hexdigest(),
        jit=game.jit_active,
    )
    print(score, flush=True)
    write_json(out / "campaign.json", dict(score, bouts=rows))
    (out / "campaign.pads").write_bytes(controls)
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    play(Network.load(args.policy), args.out)


if __name__ == "__main__":
    main()
