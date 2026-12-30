"""Discounted shaped returns, measured in decisions. A truncation has no terminal target."""

import numpy as np

DISCOUNT = 0.997
FINISH = 500.0
DEATH = -1.0


def returns(x: np.ndarray, won: bool) -> np.ndarray:
    # Shaping telescopes. Every death from a given state has the same value.
    result = DEATH - (x.astype(np.float64) - 40) * 0.05
    if won:
        result += (FINISH - DEATH) * DISCOUNT ** np.arange(len(x) - 1, -1, -1)
    return result.astype(np.float32)


def episode_return(x: int, steps: int, won: bool, dead: bool) -> float | None:
    if not steps or not (won or dead):
        return None
    return DEATH - (x - 40) * 0.05 + ((FINISH - DEATH) * DISCOUNT ** (steps - 1) if won else 0.0)
