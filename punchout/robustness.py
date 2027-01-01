"""Play the greedy actor from each bell with unseen delays or one changed move."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from mario_single_env.punchout import Fight
from mario_single_env.punchout import Outcome

from mario_rl.runtime import write_json

from .evaluate import compete
from .game import BOUTS
from .game import Match
from .game import Opening
from .game import console
from .policy import Network


def bells(pads: bytes, bouts: int = BOUTS) -> Iterator[Opening]:
    game = console(render=True)
    opponent = 0
    for i, pad in enumerate(pads):
        fight = Fight(game)
        if fight.ready and fight.opponent == opponent:
            if fight.round != 1:
                raise ValueError(f"Missed the bell for opponent {opponent}")
            yield Opening(game.save_state(), pads[:i], opponent)
            opponent += 1
        game.step_raw_render(pad)
    if opponent != bouts or Fight(game).outcome != Outcome.WON:
        raise ValueError("Expected a complete campaign")


def trial(initial: Opening, net: Network, *, delay: int = 0, mistake: int | None = None) -> dict:
    match = Match.restore(initial, render=True)
    for _ in range(delay):
        match.send(0)
    compete(match, net, mistake=mistake)
    if mistake is not None and len(match.rows) <= mistake:
        raise ValueError("The chosen decision never occurred")
    return dict(match.summary(), delay=delay, mistake=mistake)


def interventions(length: int) -> tuple[int, ...]:
    if length < 5:
        raise ValueError("Five mistakes require five distinct decisions")
    return tuple(i * length // 5 for i in range(5))


def evaluate(net: Network, pads: bytes) -> list[dict]:
    rows = []
    for initial in bells(pads):
        control = trial(initial, net)
        if control["result"] != "WON":
            raise ValueError("The actor missed the unperturbed start")
        rows.append(control)
        starts = [trial(initial, net, delay=i) for i in range(1, 31, 2)]
        mistakes = [trial(initial, net, mistake=i) for i in interventions(control["decisions"])]
        for label, results in (("delay", starts), ("mistake", mistakes)):
            wins = sum(r["result"] == "WON" for r in results)
            print(f"{initial.opponent:2d} {label} {wins}/{len(results)}", flush=True)
            rows.extend(results)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = evaluate(Network.load(args.policy), args.campaign.read_bytes())
    write_json(args.out, results)


if __name__ == "__main__":
    main()
