"""Discounted shaped returns, measured in decisions. A truncation has no terminal target."""

import math

import numpy as np

from .game import signed_x

DISCOUNT = 0.997
FINISH = 500.0
DEATH = -1.0


def failure_return(x: int | np.ndarray) -> float | np.ndarray:
    return DEATH - (x - 40) * 0.05


def continuation(value: float, x: int, elapsed: int) -> float:
    # Remove the leaf's position potential before comparing returns at the same root.
    if not math.isfinite(value):
        raise ValueError("Non-finite leaf value")
    future = (FINISH * value - failure_return(signed_x(x))) / (FINISH - DEATH)
    return min(0.99, max(-0.99, DISCOUNT**elapsed * future))


def returns(x: np.ndarray, won: bool) -> np.ndarray:
    # Shaping telescopes. Every death from a given state has the same value.
    result = failure_return(x.astype(np.float64))
    if won:
        result += (FINISH - DEATH) * DISCOUNT ** np.arange(len(x) - 1, -1, -1)
    return result.astype(np.float32)


def episode_return(x: int, steps: int, won: bool, dead: bool) -> float | None:
    if not steps or not (won or dead):
        return None
    return failure_return(x) + ((FINISH - DEATH) * DISCOUNT ** (steps - 1) if won else 0.0)
