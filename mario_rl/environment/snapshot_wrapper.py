"""
Snapshot wrapper for Mario environment.

This wrapper adds intelligent save/restore functionality based on
death hotspots. It intercepts step() calls and handles:
- Saving snapshots at strategic positions (before hotspots, time-based)
- Restoring from snapshots on death
- Tracking save/restore statistics
"""

from __future__ import annotations

from typing import Any
from pathlib import Path
from typing import Tuple
from dataclasses import field
from dataclasses import dataclass

import numpy as np

from mario_rl.core.config import SnapshotConfig
from mario_rl.core.config import LEVEL_DISCOUNT
from mario_rl.core.level_rates import Attempt
from mario_rl.training.snapshot_handler import SnapshotHandler
from mario_rl.training.snapshot_state_machine import SnapshotAction
from mario_rl.training.snapshot_handler import create_snapshot_handler


@dataclass
class SnapshotMarioEnvironment:
    """
    Mario environment with intelligent snapshot save/restore.

    Wraps a MarioEnvironment and adds:
    - Death hotspot-aware snapshot saving
    - Automatic restore on death
    - Progress tracking to avoid infinite restore loops

    Usage:
        from mario_rl.environment.factory import create_mario_env
        from mario_rl.environment.snapshot_wrapper import SnapshotMarioEnvironment

        base_env = create_mario_env(level=(1, 1))
        env = SnapshotMarioEnvironment(
            env=base_env,
            hotspot_path=Path("death_hotspots.json"),
        )

        obs, info = env.reset()
        for _ in range(1000):
            action = agent.act(obs)
            obs, reward, done, truncated, info = env.step(action)
            # Snapshots are handled automatically!

    Attributes:
        env: The underlying MarioEnvironment
        hotspot_path: Path to death hotspots JSON file
        checkpoint_interval: Game ticks between time-based checkpoints
        max_restores_without_progress: Max restores before giving up
    """

    env: Any  # MarioEnvironment
    hotspot_path: Path | None = None
    checkpoint_interval: int = SnapshotConfig.interval
    max_restores_without_progress: int = 3
    hotspot_approach_distance: int = 100
    hotspot_save_offset: int = 50
    enabled: bool = True

    # Internal components
    _handler: SnapshotHandler = field(init=False, repr=False)
    _attempt_time: int = field(init=False, default=0)
    _attempt_x: int = field(init=False, default=0)
    _attempt_reward: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        if self.enabled:
            self._handler = create_snapshot_handler(
                base_env=self.env.base_env,
                frame_stack=self.env.fstack,
                hotspot_path=self.hotspot_path,
                checkpoint_interval=self.checkpoint_interval,
                max_restores_without_progress=self.max_restores_without_progress,
                hotspot_approach_distance=self.hotspot_approach_distance,
                hotspot_save_offset=self.hotspot_save_offset,
            )

    @property
    def action_space(self) -> Any:
        return self.env.action_space

    @property
    def observation_space(self) -> Any:
        return self.env.observation_space

    @property
    def base_env(self) -> Any:
        """Access to base NES environment."""
        return self.env.base_env

    @property
    def unwrapped(self) -> Any:
        """Access to unwrapped NES environment (for MCTS save/restore).

        Returns the actual NES emulator which has dump_state()/load_state().
        """
        return self.env.base_env.env

    @property
    def fstack(self) -> Any:
        """Access to frame stack wrapper."""
        return self.env.fstack

    @property
    def snapshot_stats(self) -> dict[str, int]:
        """Get current snapshot statistics."""
        if self.enabled:
            return self._handler.get_stats()
        return {
            "snapshot_saves": 0,
            "snapshot_restores": 0,
            "saves_this_episode": 0,
            "restores_this_episode": 0,
        }

    @property
    def total_saves(self) -> int:
        """Total snapshots saved."""
        return self._handler.total_saves if self.enabled else 0

    @property
    def total_restores(self) -> int:
        """Total snapshots restored."""
        return self._handler.total_restores if self.enabled else 0

    def reset(self, **kwargs) -> Tuple[np.ndarray, dict]:
        """Reset environment and snapshot handler."""
        obs, info = self.env.reset(**kwargs)
        self._attempt_time = info.get("time", 0)
        self._attempt_x = int(info["x_pos"])
        self._attempt_reward = 0.0

        if self.enabled:
            self._handler.reset_episode(start_time=info.get("time"))

        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """
        Step environment with snapshot handling.

        If a death occurs and a snapshot is available, the environment
        will be restored and the episode will continue (done=False).
        If too many restores fail, the episode ends (done=True).

        Returns:
            Standard Gym tuple: (obs, reward, terminated, truncated, info)
            Additional info keys:
            - snapshot_action: The action taken (save/restore/none)
            - snapshot_saved: True if a save occurred
            - snapshot_restored: True if a restore occurred
        """
        # Take the step
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        self._attempt_reward += reward
        if done:
            # The handler can replace the terminal position and timer with the saved ones.
            attempt = Attempt.finish(
                info,
                self._attempt_reward,
                self._attempt_time - info["time"],
                start_x=self._attempt_x,
                restored=self.enabled and self._handler.restores_this_episode > 0,
            )
            info["is_timeout"] = bool(attempt.timeouts)

        if not self.enabled:
            if done:
                info["attempt"] = attempt
            return obs, reward, terminated, truncated, info

        # Process through snapshot handler
        result = self._handler.process_step(
            obs=obs,
            info=info,
            done=done,
        )

        # Add snapshot info to info dict
        info["snapshot_action"] = result.action_taken.name
        info["snapshot_saved"] = result.action_taken == SnapshotAction.SAVE_SNAPSHOT
        info["snapshot_restored"] = result.observation is not None
        if done:
            info["attempt"] = attempt

        if result.observation is not None:
            self._attempt_time = info["time"]
            self._attempt_x = int(info["x_pos"])
            self._attempt_reward = 0.0
            self.env.restore_tracking(info)
            info["actual_death"] = True
            return result.observation, reward, False, False, info

        if done and attempt.deaths:
            info["actual_death"] = True
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Close the environment."""
        self.env.close()


def create_snapshot_mario_env(
    level: Any = (1, 1),
    render_frames: bool = False,
    hotspot_path: Path | None = None,
    checkpoint_interval: int = SnapshotConfig.interval,
    max_restores_without_progress: int = 3,
    enabled: bool = True,
    sum_rewards: bool = False,
    action_history_len: int = 4,
    input_type: str = "frames",
    gamma: float = LEVEL_DISCOUNT,
    pipes: bool | None = None,
) -> SnapshotMarioEnvironment:
    """
    Factory function to create a Mario environment with snapshot support.

    Args:
        level: Level specification - tuple (world, stage) or "random"/"sequential"
        render_frames: Whether to render frames for visualization
        hotspot_path: Path to death hotspots JSON file
        checkpoint_interval: Game ticks between time-based checkpoints
        max_restores_without_progress: Max restores before giving up
        enabled: Whether snapshot functionality is enabled
        sum_rewards: Report the sum or last raw frame reward in info["raw_reward"].
        gamma: Discount used by the learner and level reward.
        action_history_len: If > 0, track this many previous actions in info dict.
        input_type: "frames" for visual observations (4x64x64) or "ram" for NES RAM (2048)

    Returns:
        SnapshotMarioEnvironment with full snapshot support
    """
    from mario_rl.environment.factory import create_ram_env
    from mario_rl.environment.factory import create_mario_env

    if input_type == "ram":
        base_env = create_ram_env(
            level=level,
            render_frames=render_frames,
            action_history_len=action_history_len,
            pipes=pipes,
            gamma=gamma,
            sum_rewards=sum_rewards,
        )
    else:
        base_env = create_mario_env(
            level=level,
            render_frames=render_frames,
            gamma=gamma,
            sum_rewards=sum_rewards,
            action_history_len=action_history_len,
            pipes=pipes,
        )

    return SnapshotMarioEnvironment(
        env=base_env,
        hotspot_path=hotspot_path,
        checkpoint_interval=checkpoint_interval,
        max_restores_without_progress=max_restores_without_progress,
        enabled=enabled,
    )
