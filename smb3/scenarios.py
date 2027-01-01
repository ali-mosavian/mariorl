"""Start perturbations in native frames, with disjoint training and evaluation sets."""

import random

from .game import RUN

TRAIN_DELAYS = tuple(range(0, 30, 2))
TRAIN_MISTAKES = tuple(range(2, 102, 2))
CHECK = (0, 2, 6, 12, 24)
TEACHER_DELAYS = (0,) * 3 + CHECK
HELD_OUT = (1, 3, 5, 7, 9, 13, 17, 19, 23, 29)
SHIFT = (32, 47, 63, 80, 96)
MISTAKES = tuple(range(5, 105, 10))


def training_start(turn: int, offset: int, seed: int) -> tuple[int, int | None]:
    cycle, position = divmod(turn, len(TRAIN_DELAYS))
    delay = TRAIN_DELAYS[(position + offset) % len(TRAIN_DELAYS)]
    mistake = random.Random(seed).choice(TRAIN_MISTAKES) if (cycle + position) % 2 else None
    return delay, mistake


def perturb(pad: int) -> int:
    return 0 if pad else RUN
