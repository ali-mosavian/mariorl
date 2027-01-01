"""Player-relative terrain and moving objects, shared by search and greedy play."""

from __future__ import annotations

from dataclasses import dataclass

from mario_single_env import smb3 as native

from .game import Console

INPUTS = native.inputs


def observe(game: Console, previous: int) -> bytes:
    return native.observe(game.env, previous)


@dataclass(slots=True, frozen=True)
class Scene:
    x: int
    y: int
    scroll: int
    room: bytes
    automatic: bool
    transit: bool
    grounded: bool
    width: int
    target: tuple[int, int] | None = None
    pickup: bool = False

    @classmethod
    def read(cls, game: Console) -> Scene:
        return cls(*native.scene(game.env))
