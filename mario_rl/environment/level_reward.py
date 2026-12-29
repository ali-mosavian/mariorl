"""Level completion with distance-based potential shaping per agent decision."""

from typing import Any

import gymnasium as gym
import numpy as np

from mario_rl.core.config import LEVEL_DISCOUNT

FINISH_REWARD = 500.0
DEATH_REWARD = -1.0
SPAWN_X = 40


def potential(x: int | np.ndarray) -> float | np.ndarray:
    return (x - SPAWN_X) * 0.05


def discounted_return(decisions: int, clear: bool, *, terminal: bool, start_x: int = SPAWN_X) -> float | None:
    # The potential terms cancel except at the first state. A cutoff has no terminal target.
    if not decisions or not terminal:
        return None
    bonus = (FINISH_REWARD - DEATH_REWARD) * LEVEL_DISCOUNT ** (decisions - 1) if clear else 0.0
    return float(DEATH_REWARD - potential(start_x) + bonus)


def level_reward(
    previous_x: int | np.ndarray,
    x: int | np.ndarray,
    done: bool | np.ndarray,
    flag: bool | np.ndarray,
    gamma: float = LEVEL_DISCOUNT,
    flag_bonus: float = FINISH_REWARD,
    death_penalty: float = DEATH_REWARD,
) -> float | np.ndarray:
    # A loss returns exactly death_penalty from spawn regardless of how long Mario hides.
    running = gamma * potential(x) + (1 - gamma) * death_penalty
    if isinstance(done, np.ndarray):
        terminal = np.where(flag, flag_bonus, death_penalty)
        return np.where(done, terminal, running) - potential(previous_x)
    if done:
        return (flag_bonus if flag else death_penalty) - potential(previous_x)
    return running - potential(previous_x)


class LevelReward(gym.Wrapper):
    def __init__(self, env: gym.Env, gamma: float = LEVEL_DISCOUNT):
        super().__init__(env)
        self.gamma = gamma
        self.previous_x = SPAWN_X

    def reset(self, **kwargs: Any) -> tuple[Any, dict]:
        obs, info = self.env.reset(**kwargs)
        self.previous_x = info["x_pos"]
        return obs, info

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        info["raw_reward"] = raw_reward
        x = info["x_pos"]
        reward = level_reward(self.previous_x, x, terminated or truncated, info["flag_get"], self.gamma)
        self.previous_x = x
        return obs, float(reward), terminated, truncated, info
