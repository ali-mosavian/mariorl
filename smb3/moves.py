"""State-dependent proposals for a short controller sequence. No stage identifiers."""

from __future__ import annotations

import random

from mario_single_env import smb3 as native

from .game import BUTTONS
from .game import DOWN
from .game import JUMP
from .game import LATERAL
from .game import RIGHT
from .game import RUN
from .game import UP
from .game import A
from .observation import Scene

CHUNK = native.chunk
WIDTH = native.width


def propose(scene: Scene, previous: int, rng: random.Random, *, guided: bool) -> list[bytes]:
    running = bytes([RUN]) * CHUNK
    jumping = bytes([JUMP]) * CHUNK
    delay = rng.randrange(1, CHUNK)
    launch = running[:delay] + jumping[delay:]
    release = jumping[:delay] + running[delay:]
    moves = [running, jumping, launch, release]
    if scene.grounded and previous & A:
        moves.insert(0, running[:1] + jumping[1:])
    moves.extend(bytes([pad]) * CHUNK for pad in (UP, DOWN))
    lateral = LATERAL if scene.automatic or scene.target or scene.width <= 512 else (0, A, RIGHT)
    moves.extend(bytes([pad]) * CHUNK for pad in rng.sample(lateral, 2))
    moves = list(dict.fromkeys(moves))
    rng.shuffle(moves)
    if guided:
        # An empty proposal asks the policy for a fresh decision after every input.
        moves.insert(0, b"")
    while len(moves) < WIDTH:
        pad = rng.choice(BUTTONS)
        n = rng.randrange(1, CHUNK + 1)
        candidate = bytes([pad]) * n + bytes([rng.choice((RUN, JUMP))]) * (CHUNK - n)
        if candidate not in moves:
            moves.append(candidate)
    return moves[:WIDTH]
