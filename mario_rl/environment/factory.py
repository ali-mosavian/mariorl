"""
Environment factory for creating wrapped Mario environments.

This is the single source of truth for environment creation.
All other modules should use this factory.
"""

from typing import Any
from typing import Tuple

import numpy as np
from nes_py.wrappers import JoypadSpace

from mario_rl.core.config import LevelType
from mario_rl.core.config import LEVEL_DISCOUNT
from mario_rl.environment.controls import movements
from mario_rl.environment.level_reward import LevelReward
from mario_rl.environment.wrappers import SkipFrame
from mario_rl.environment.frame_stack import FrameStack
from mario_rl.environment.wrappers import ResizeObservation
from mario_rl.environment.wrappers import ActionHistoryWrapper
from mario_rl.environment.wrappers import GrayScaleObservation
from mario_rl.environment.wrappers import RAMObservationWrapper
from mario_rl.environment.mariogym import SuperMarioBrosMultiLevel


class MarioEnvironment:
    """
    Container for a wrapped Mario environment and its components.

    Provides access to the full wrapped environment, the base environment
    (for save/restore), and the frame stack wrapper (if using pixel obs).
    """

    def __init__(
        self,
        env: Any,
        base_env: SuperMarioBrosMultiLevel,
        fstack: FrameStack | None,
    ):
        self.env = env
        self.base_env = base_env
        self.fstack = fstack

    @property
    def action_space(self) -> Any:
        return self.env.action_space

    @property
    def observation_space(self) -> Any:
        return self.env.observation_space

    def reset(self, **kwargs) -> Tuple[np.ndarray, dict]:
        result = self.env.reset(**kwargs)
        return (np.asarray(result[0]), dict(result[1]))

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        result = self.env.step(action)
        return (np.asarray(result[0]), float(result[1]), bool(result[2]), bool(result[3]), dict(result[4]))

    def restore_tracking(self, info: dict[str, Any]) -> None:
        self.env.set_wrapper_attr("previous_x", info["x_pos"])
        if (actions := info.get("action_history")) is not None:
            history = self.env.get_wrapper_attr("action_history")
            history.clear()
            history.extend(np.where(actions.any(axis=1), actions.argmax(axis=1), -1).tolist())

    def render(self, mode: str = "rgb_array") -> np.ndarray | None:
        """Render the current frame.

        Args:
            mode: "rgb_array" returns RGB numpy array, "human" displays window

        Returns:
            RGB frame as numpy array if mode="rgb_array", None otherwise
        """
        return self.base_env.render(mode=mode)

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass


def _level_controls(
    base_env: SuperMarioBrosMultiLevel,
    render_frames: bool,
    sum_rewards: bool,
    gamma: float,
    action_history_len: int,
    pipes: bool | None,
) -> Any:
    env = JoypadSpace(base_env, actions=movements(base_env.level, pipes))
    env = SkipFrame(env, skip=4, render_frames=render_frames, sum_rewards=sum_rewards)
    env = LevelReward(env, gamma)
    if action_history_len > 0:
        env = ActionHistoryWrapper(env, history_len=action_history_len, num_actions=env.action_space.n)
    return env


def create_mario_env(
    level: LevelType = (1, 1),
    render_frames: bool = False,
    lz4_compress: bool = True,
    sum_rewards: bool = False,
    action_history_len: int = 4,
    gamma: float = LEVEL_DISCOUNT,
    pipes: bool | None = None,
) -> MarioEnvironment:
    """
    Create a wrapped Mario environment.

    Args:
        level: Level specification - tuple (world, stage) or "random"/"sequential"
        render_frames: Whether to render frames for visualization
        lz4_compress: Whether to use LZ4 compression for frame stacking (saves memory)
        sum_rewards: Report the sum or last raw frame reward in info["raw_reward"].
        gamma: Discount used by the learner and level reward.
        action_history_len: If > 0, track this many previous actions and include in info dict.
                           Helps the network understand action effects (e.g., jump timing).

    Returns:
        MarioEnvironment containing the wrapped env and components
    """
    if render_frames:
        try:
            from pyglet.window import key
            import nes_py._image_viewer as _iv

            _iv.key = key
        except Exception:
            pass

    base_env = SuperMarioBrosMultiLevel(level=level)
    env = _level_controls(base_env, render_frames, sum_rewards, gamma, action_history_len, pipes)
    env = GrayScaleObservation(env, keep_dim=False)
    env = ResizeObservation(env, shape=64)

    # Note: Normalization (x/255) is done in the neural network on GPU
    # This keeps observations as uint8 (smaller memory, faster transfer)
    # LZ4 compression further reduces memory for replay buffer storage
    fstack = FrameStack(env, num_stack=4, lz4_compress=lz4_compress)

    return MarioEnvironment(env=fstack, base_env=base_env, fstack=fstack)


def create_ram_env(
    level: LevelType = (1, 1),
    render_frames: bool = False,
    action_history_len: int = 4,
    gamma: float = LEVEL_DISCOUNT,
    sum_rewards: bool = False,
    pipes: bool | None = None,
) -> MarioEnvironment:
    """
    Create a RAM-based Mario environment.

    Returns NES RAM (2048 bytes) as observation instead of pixel frames.
    This is a simpler, lower-dimensional representation that contains the
    full game state.

    Args:
        level: Level specification - tuple (world, stage) or "random"/"sequential"
        render_frames: Whether to render frames for visualization
        sum_rewards: Report the sum or last raw frame reward in info["raw_reward"].
        gamma: Discount used by the learner and level reward.
        action_history_len: Previous controls to include in info["action_history"].

    Returns:
        MarioEnvironment with RAM observations of shape (2048,)
    """
    if render_frames:
        try:
            from pyglet.window import key
            import nes_py._image_viewer as _iv

            _iv.key = key
        except Exception:
            pass

    base_env = SuperMarioBrosMultiLevel(level=level)
    env = _level_controls(base_env, render_frames, sum_rewards, gamma, action_history_len, pipes)
    # Return RAM instead of pixels - no frame stacking needed
    env = RAMObservationWrapper(env)

    return MarioEnvironment(env=env, base_env=base_env, fstack=None)


# Backwards compatibility - returns tuple like old create_env
def create_env(
    level: LevelType = (1, 1),
    render_frames: bool = False,
    lz4_compress: bool = True,
) -> Tuple[Any, SuperMarioBrosMultiLevel, FrameStack | None]:
    """
    Create a wrapped Mario environment (legacy interface).

    Args:
        level: Level specification
        render_frames: Whether to render frames
        lz4_compress: Whether to use LZ4 compression for frame stacking

    Returns:
        Tuple of (env, base_env, fstack)
    """
    mario_env = create_mario_env(level, render_frames, lz4_compress)
    return mario_env.env, mario_env.base_env, mario_env.fstack
