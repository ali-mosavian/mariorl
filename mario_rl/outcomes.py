"""Terminal and nonterminal outcomes of a search visit."""

from enum import IntEnum


class Result(IntEnum):
    WIN = 0
    DEATH = 1
    STALL = 2
    CUTOFF = 3
