"""
Core data types as frozen dataclasses.

Using frozen dataclasses with slots for:
- Named field access (clearer than tuple indexing)
- Memory efficiency (slots)
- Immutability (frozen)
- Built-in type hints
"""

from typing import Any
from typing import TYPE_CHECKING
from dataclasses import dataclass

import numpy as np

if TYPE_CHECKING:
    from mario_rl.environment.frame_stack import LazyFrames


@dataclass(frozen=True, slots=True)
class Transition:
    """A single experience transition.

    Attributes:
        state: Current observation (LazyFrames for memory efficiency, or np.ndarray).
        action: Action taken.
        reward: Reward received.
        next_state: Next observation (LazyFrames for memory efficiency, or np.ndarray).
        done: Whether episode terminated.
        flag_get: Whether flag was captured (for priority boost).
        max_x: Maximum X position reached (for quality scoring).
        action_history: One-hot encoded previous actions (history_len, num_actions).
        next_action_history: Action history for next state.
        danger_target: Target for auxiliary danger prediction (num_bins,).
                      Built from death positions relative to current x_pos.
        level_id: Level identifier (e.g., "1-1") for difficulty-aware sampling.
        x_pos: X position at this transition for difficulty-aware sampling.
    """

    state: "np.ndarray | LazyFrames | Any"  # LazyFrames preferred for memory efficiency
    action: int
    reward: float
    next_state: "np.ndarray | LazyFrames | Any"  # LazyFrames preferred for memory efficiency
    done: bool
    flag_get: bool = False
    max_x: int = 0
    action_history: np.ndarray | None = None
    next_action_history: np.ndarray | None = None
    danger_target: np.ndarray | None = None
    level_id: str | None = None
    x_pos: int = 0


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    """Saved game state for checkpoint restore."""

    observation: np.ndarray
    frame_queue: tuple  # Tuple of np.ndarray frames (immutable)
    nes_state: np.ndarray
    info: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TreeNode:
    """Result from SumTree lookup."""

    leaf_idx: int
    priority: float
    data_idx: int


@dataclass(frozen=True, slots=True)
class PERBatch:
    """Sampled batch from Prioritized Experience Replay buffer."""

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    dones: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True, slots=True)
class WorkerStatus:
    """Status update from worker to UI."""

    worker_id: int
    episode: int
    step: int
    reward: float
    x_pos: int
    game_time: int
    best_x: int
    best_x_ever: int
    deaths: int
    flags: int
    epsilon: float
    experiences: int
    weight_sync_count: int
    gradients_sent: int
    steps_per_sec: float
    snapshot_restores: int
    restores_without_progress: int
    max_restores: int
    current_level: str
    last_weight_sync: float
    rolling_avg_reward: float
    per_beta: float
    avg_speed: float
    avg_x_at_death: float
    avg_time_to_flag: float
    entropy: float
    last_action_time: float
    # Buffer diagnostics
    buffer_size: int = 0
    buffer_capacity: int = 0
    buffer_fill_pct: float = 0.0
    can_train: bool = False
    # Elite buffer diagnostics
    elite_size: int = 0
    elite_capacity: int = 0
    elite_min_quality: float = 0.0
    elite_max_quality: float = 0.0


@dataclass(frozen=True, slots=True)
class GradientMetrics:
    """Metrics computed during gradient calculation."""

    loss: float
    q_mean: float
    q_max: float
    td_error: float
    per_beta: float
    entropy: float
    avg_reward: float
    avg_speed: float
    total_deaths: int
    total_flags: int
    best_x_ever: int


@dataclass(frozen=True, slots=True)
class GradientPacket:
    """Gradient data sent from worker to learner."""

    grads: dict  # name -> tensor
    timesteps: int
    episodes: int
    worker_id: int
    weight_version: int
    metrics: GradientMetrics
