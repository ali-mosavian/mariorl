"""Start each bout by controller input and confirm the game's decision in a rendered replay."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from mario_single_env import MarioSingleEnv
from mario_single_env.punchout import Fight
from mario_single_env.punchout import Outcome
from mario_single_env.punchout import moves
from mario_single_env.punchout import observe
from mario_single_env.punchout import reward
from mario_single_env.punchout import start

from mario_rl.rom import checked_rom

SHA256 = "0435f6d9bcfeb474a592c3a950530a99c03a6f6cacff793dc88f822bb8cc6952"
LIMIT = 24000
BOUTS = 14


@cache
def rom_path() -> str:
    return checked_rom("PUNCHOUT_ROM", SHA256)


def console(render: bool = False) -> MarioSingleEnv:
    game = MarioSingleEnv(rom_path())
    game.capture_rgb = False
    if not render and not game.jit_active:
        raise RuntimeError("Search requires the CPU JIT")
    return game


def menu(frame: int) -> int:
    return start if frame >= 90 and frame % 30 < 8 else 0


def enter(game: MarioSingleEnv, render: bool) -> bytes:
    step = game.step_raw_render if render else game.step_raw
    pads = bytearray()
    for i in range(6000):
        current = Fight(game)
        if current.ready:
            return bytes(pads)
        pad = menu(i) if current.outcome == Outcome.INTERVAL else 0
        step(pad)
        pads.append(pad)
    raise RuntimeError("No playable bout after the transition")


@dataclass(frozen=True, slots=True)
class Opening:
    snapshot: np.ndarray
    inputs: bytes
    opponent: int


def opening(prefix: Path | None) -> Opening:
    game = console(render=True)
    inputs = prefix.read_bytes() if prefix else b""
    for pad in inputs:
        game.step_raw_render(pad)
    if inputs and Fight(game).outcome != Outcome.WON:
        raise ValueError("The previous match was not won")
    inputs += enter(game, True)
    bout = Fight(game)
    if bout.round != 1 or bout.down or bout.knocked or (not prefix and bout.opponent):
        raise RuntimeError("Expected a fresh first round")
    return Opening(game.save_state(), inputs, bout.opponent)


class Match:
    @classmethod
    def restore(cls, initial: Opening, *, render: bool = False) -> Match:
        game = console(render=render)
        game.load_state(initial.snapshot)
        match = cls(game, render=render)
        if match.opponent != initial.opponent:
            raise ValueError("Mismatched opponent in snapshot")
        return match

    def __init__(self, game: MarioSingleEnv, *, render: bool = False) -> None:
        self.env = game
        self.step = self.env.step_raw_render if render else self.env.step_raw
        self.fight = Fight(self.env)
        self.opponent = self.fight.opponent
        self.inputs = bytearray()
        self.rows: list[tuple[int, bytes, int]] = []
        self.score = 0.0

    @property
    def finished(self) -> bool:
        return self.fight.done or len(self.inputs) >= LIMIT

    def send(self, pad: int) -> None:
        before = self.fight
        self.step(pad)
        self.inputs.append(pad)
        self.fight = Fight(self.env)
        if self.fight.opponent != self.opponent:
            raise RuntimeError("Opponent changed before a result")
        if before.outcome == Outcome.PLAYING:
            self.score += reward(before, self.fight)

    def advance(self) -> None:
        frame = 0
        while not self.finished and not self.fight.ready:
            self.send(menu(frame) if self.fight.outcome == Outcome.INTERVAL else 0)
            frame += 1

    def act(self, move: int) -> None:
        if not self.fight.ready or self.finished:
            raise ValueError("Expected an active bout")
        self.rows.append((len(self.inputs), observe(self.env), move))
        for pad in moves[move]:
            self.send(pad)
            if self.finished or self.fight.outcome != Outcome.PLAYING:
                break

    def summary(self) -> dict:
        f = self.fight
        return dict(
            opponent=self.opponent,
            result=f.outcome.name if f.done else "CUTOFF",
            frames=len(self.inputs),
            round=f.round,
            seconds=f.seconds,
            knockdowns=f.knocked,
            falls=f.down,
            hp=f.hp,
            rival=f.rival,
            decisions=len(self.rows),
            reward=self.score,
        )


def verify(initial: Opening, match: Match) -> None:
    game = console(render=True)
    game.load_state(initial.snapshot)
    for i, pad in enumerate(match.inputs):
        game.step_raw_render(pad)
        if Fight(game).done and i + 1 < len(match.inputs):
            raise RuntimeError("Replay ended early")
    if not np.array_equal(game.save_state(), match.env.save_state()):
        raise RuntimeError("Rendered replay changed the final state")
