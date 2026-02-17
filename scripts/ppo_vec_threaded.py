#!/usr/bin/env python
"""Vectorized PPO training script using C++ threaded emulation.

Uses C++ VectorMarioEnv for parallel environment collection with
GPU-based frame preprocessing. This avoids Python multiprocessing overhead
and leverages C++ threads for true parallelism with C++ game logic.

Implements Proximal Policy Optimization with:
- Actor-Critic network with shared CNN backbone
- GAE (Generalized Advantage Estimation)
- Clipped surrogate objective
- Value function clipping
- Entropy bonus for exploration
- GPU-based frame preprocessing (grayscale, resize, stack)

Logs metrics compatible with the Streamlit dashboard.

Usage:
    uv run python scripts/ppo_vec_threaded.py --envs 16 --steps 1000000
"""

import math
import sys
import time
from pathlib import Path
from collections import deque
from datetime import datetime
from dataclasses import dataclass

import click
import torch
import numpy as np
import torch.nn as nn

# Enable TF32 for faster matmul on Ampere+ GPUs
torch.set_float32_matmul_precision('high')
from tqdm import tqdm
import torch.nn.functional as F
from gymnasium.spaces import Box
from gymnasium.spaces import Discrete

# Import C++ VectorMarioEnv
sys.path.insert(0, str(Path(__file__).parent.parent / "vendor/nes-py/nes_py/nes"))
import shutil
shutil.copy(
    Path(__file__).parent.parent / "vendor/nes-py/nes_py/nes/libemulator.so",
    Path(__file__).parent.parent / "vendor/nes-py/nes_py/nes/emulator.so"
)
from emulator import VectorMarioEnv as CppVectorMarioEnv
from emulator import LevelMode as CppLevelMode

# Also import Python version for fallback comparison
from gym_super_mario_bros.smb_game import LevelMode

from mario_rl.agent.ddqn_net import layer_init
from mario_rl.agent.ddqn_net import DDQNBackbone
from mario_rl.metrics.logger import MetricLogger
from mario_rl.metrics.schema import CoordinatorMetrics
from mario_rl.agent.ddqn_net import set_skip_weight_init


def log(msg: str) -> None:
    """Print and flush immediately."""
    print(msg)
    sys.stdout.flush()


# =============================================================================
# GPU Frame Preprocessor (Compilable)
# =============================================================================


class FramePreprocessor(nn.Module):
    """Compilable frame preprocessing module.

    Converts RGB uint8 frames to grayscale or resized RGB uint8.
    This is a pure function with no state, so it can be compiled.
    """

    def __init__(self, size: int = 64, use_rgb: bool = False):
        super().__init__()
        self.size = size
        self.use_rgb = use_rgb
        # Register grayscale weights as buffer (ITU-R BT.601)
        self.register_buffer("rgb_weights", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert RGB uint8 tensor to grayscale or resized RGB uint8 tensor.

        Args:
            x: (B, 3, H, W) uint8 tensor [0, 255]

        Returns:
            If use_rgb: (B, 3, size, size) uint8 tensor [0, 255]
            If grayscale: (B, size, size) uint8 tensor [0, 255]
        """
        # Convert to float for interpolation
        x = x.float()

        if not self.use_rgb:
            # Grayscale via weighted sum
            x = (x * self.rgb_weights).sum(dim=1, keepdim=True)  # (B, 1, H, W)

        # Resize to target size
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)

        # Back to uint8
        x = x.clamp(0, 255).to(torch.uint8)
        
        if not self.use_rgb:
            return x.squeeze(1)  # (B, 64, 64)
        else:
            return x  # (B, 3, 64, 64)


class GPUPreprocessor:
    """GPU-based frame preprocessing and stacking.

    Converts raw RGB frames (B, 240, 256, 3) uint8 to grayscale or RGB, resized,
    stacked tensors on GPU.

    Output shapes:
    - Grayscale: (B, num_stack, size, size) uint8
    - RGB: (B, num_stack * 3, size, size) uint8 (flattened RGB channels)

    Uses a compiled FramePreprocessor module for the core transforms.
    """

    def __init__(
        self,
        num_envs: int,
        num_stack: int = 4,
        size: int = 64,
        device: str = "cuda",
        compile_preprocessor: bool = True,
        use_rgb: bool = False,
    ):
        self.device = device
        self.num_envs = num_envs
        self.num_stack = num_stack
        self.size = size
        self.use_rgb = use_rgb
        
        # Calculate channels per frame and total channels
        self.channels_per_frame = 3 if use_rgb else 1
        self.total_channels = num_stack * self.channels_per_frame

        # Frame stack buffer on GPU: (num_envs, total_channels, H, W) as uint8
        self.frame_buffer = torch.zeros(
            (num_envs, self.total_channels, size, size),
            dtype=torch.uint8,
            device=device,
        )

        # Compilable preprocessing module
        self._preprocessor = FramePreprocessor(size, use_rgb=use_rgb).to(device)
        if compile_preprocessor:
            try:
                self._preprocessor = torch.compile(self._preprocessor, mode="max-autotune", fullgraph=True)
                log(f"  ✓ Frame preprocessor compiled ({'RGB' if use_rgb else 'grayscale'})")
            except Exception as e:
                log(f"  ⚠ Could not compile preprocessor: {e}")

    def _process_frame(self, obs: np.ndarray) -> torch.Tensor:
        """Convert raw RGB uint8 to processed uint8 tensor.

        Args:
            obs: (B, 240, 256, 3) uint8 numpy array

        Returns:
            If use_rgb: (B, 3, 64, 64) uint8 tensor on GPU
            If grayscale: (B, 64, 64) uint8 tensor on GPU
        """
        # Transfer and permute: (B, H, W, C) -> (B, C, H, W)
        x = torch.from_numpy(np.ascontiguousarray(obs)).to(self.device, non_blocking=True)
        x = x.permute(0, 3, 1, 2)  # (B, 3, 240, 256) uint8

        # Use compiled preprocessor
        return self._preprocessor(x)

    def process(self, obs: np.ndarray) -> torch.Tensor:
        """Process frame and update stack.

        Args:
            obs: (B, 240, 256, 3) uint8 numpy array

        Returns:
            (B, total_channels, 64, 64) uint8 tensor on GPU
            - Grayscale: (B, num_stack, 64, 64)
            - RGB: (B, num_stack * 3, 64, 64)
        """
        frame = self._process_frame(obs)

        # Roll buffer and insert new frame
        # For RGB: roll by 3 channels, insert 3 channels
        # For grayscale: roll by 1, insert 1
        self.frame_buffer = torch.roll(self.frame_buffer, -self.channels_per_frame, dims=1)
        if self.use_rgb:
            self.frame_buffer[:, -3:] = frame  # Insert 3 RGB channels
        else:
            self.frame_buffer[:, -1] = frame  # Insert 1 grayscale channel

        return self.frame_buffer

    def reset(self, obs: np.ndarray) -> torch.Tensor:
        """Reset all frame stacks with initial observation.

        Args:
            obs: (B, 240, 256, 3) uint8 numpy array

        Returns:
            (B, total_channels, 64, 64) uint8 tensor on GPU
        """
        frame = self._process_frame(obs)
        
        if self.use_rgb:
            # frame is (B, 3, H, W), need to tile to (B, num_stack*3, H, W)
            self.frame_buffer[:] = frame.repeat(1, self.num_stack, 1, 1)
        else:
            # frame is (B, H, W), need to expand to (B, num_stack, H, W)
            self.frame_buffer[:] = frame.unsqueeze(1).expand(-1, self.num_stack, -1, -1)
        
        return self.frame_buffer

    def reset_envs(self, obs: np.ndarray, mask: np.ndarray) -> None:
        """Reset frame stacks for specific terminated environments.

        Args:
            obs: (B, 240, 256, 3) uint8 - observations (reset obs for terminated)
            mask: (B,) bool - which envs terminated
        """
        if not mask.any():
            return

        # Process only terminated envs' observations
        frame = self._process_frame(obs[mask])

        # Reset those envs' stacks
        mask_t = torch.from_numpy(mask).to(self.device)
        if self.use_rgb:
            self.frame_buffer[mask_t] = frame.repeat(1, self.num_stack, 1, 1)
        else:
            self.frame_buffer[mask_t] = frame.unsqueeze(1).expand(-1, self.num_stack, -1, -1)


# =============================================================================
# Vectorized Mario Environment Wrapper
# =============================================================================


class VectorMarioEnv:
    """Vectorized Mario environment with GPU preprocessing.

    Wraps C++ VectorMarioEnv and provides:
    - Action space mapping (7 SIMPLE_MOVEMENT -> 256 NES buttons)
    - Frame skipping (4 frames per step, still parallel)
    - Reward shaping (death penalty, flag bonus)
    - GPU-based preprocessing (grayscale or RGB, resize, stack)

    Args:
        num_envs: Number of parallel environments
        level_mode: Level selection mode (SINGLE, SEQUENTIAL, RANDOM)
        target: Target level for SINGLE mode, e.g. (1, 1)
        device: PyTorch device for GPU preprocessing
        frame_skip: Number of frames to skip per step
        frame_stack: Number of frames to stack
        obs_size: Output observation size (obs_size x obs_size)
        death_penalty: Penalty added on death
        flag_bonus: Bonus added on flag capture
        action_history_len: Length of action history to track
        use_rgb: If True, use RGB observations instead of grayscale
    """

    # SIMPLE_MOVEMENT action mapping to NES controller buttons
    # [NOOP, right, right+A, right+B, right+A+B, A, left]
    # NES buttons: A=1, B=2, select=32, start=16, up=8, down=4, left=64, right=128
    ACTION_MAP = np.array([0, 128, 129, 130, 131, 1, 64], dtype=np.uint8)

    def __init__(
        self,
        num_envs: int,
        level_mode: LevelMode = LevelMode.SEQUENTIAL,
        target: tuple[int, int] | None = None,
        device: str = "cuda",
        frame_skip: int = 4,
        frame_stack: int = 4,
        obs_size: int = 64,
        death_penalty: float = -475.0,
        flag_bonus: float = 500.0,
        action_history_len: int = 0,
        use_rgb: bool = False,
    ):
        self._num_envs = num_envs
        self._frame_skip = frame_skip
        self._death_penalty = death_penalty
        self._flag_bonus = flag_bonus
        self._device = device
        self._action_history_len = action_history_len
        self._use_rgb = use_rgb

        # Map Python LevelMode to C++ LevelMode
        cpp_level_mode = CppLevelMode.SEQUENTIAL
        if level_mode == LevelMode.SINGLE:
            cpp_level_mode = CppLevelMode.SINGLE
        elif level_mode == LevelMode.RANDOM:
            cpp_level_mode = CppLevelMode.RANDOM
        
        # Target level (default to 1-1)
        target_world = 1
        target_stage = 1
        target_area = 1
        if target is not None:
            target_world, target_stage = target
        
        # Get ROM path
        rom_path = str(Path(__file__).parent.parent / ".venv/lib/python3.12/site-packages/gym_super_mario_bros/roms/super-mario-bros.nes")
        
        # Use C++ VectorMarioEnv (parallel threading + C++ game logic)
        self._vec = CppVectorMarioEnv(
            rom_path,
            num_envs,
            level_mode=cpp_level_mode,
            target_world=target_world,
            target_stage=target_stage,
            target_area=target_area,
            auto_reset=True,
        )
        
        # Get framebuffer for observations (RGBx format)
        self._framebuffer = self._vec.screen_buffer()  # (num_envs, 240, 256, 4)
        self._obs_buffer = self._framebuffer[:, :, :, :3]  # RGB slice (zero-copy)

        # GPU preprocessor
        self._gpu = GPUPreprocessor(num_envs, frame_stack, obs_size, device, use_rgb=use_rgb)

        # Action history tracking (one-hot encoded)
        self._num_actions = 7
        if action_history_len > 0:
            self._action_history = np.zeros(
                (num_envs, action_history_len, self._num_actions),
                dtype=np.float32,
            )
        else:
            self._action_history = None

        # Gymnasium-compatible spaces
        # Grayscale: (frame_stack, obs_size, obs_size)
        # RGB: (frame_stack * 3, obs_size, obs_size)
        obs_channels = frame_stack * 3 if use_rgb else frame_stack
        self.single_observation_space = Box(
            low=0,
            high=255,
            shape=(obs_channels, obs_size, obs_size),
            dtype=np.uint8,
        )
        self.single_action_space = Discrete(self._num_actions)
        self.num_envs = num_envs

        # Pre-allocated buffers
        self._rewards = np.zeros(num_envs, dtype=np.float32)
        self._terminated = np.zeros(num_envs, dtype=bool)
        self._truncated = np.zeros(num_envs, dtype=bool)

    @property
    def observation_space(self):
        return self.single_observation_space

    @property
    def action_space(self):
        return self.single_action_space

    def reset(self, **kwargs) -> tuple[torch.Tensor, dict]:
        """Reset all environments.

        Returns:
            observations: (num_envs, num_stack, H, W) tensor on GPU
            info: Dictionary with per-env info arrays
        """
        self._vec.reset()
        obs = self._obs_buffer.copy()  # Copy RGB observations
        info = self._vec.collect_info()
        
        stacked = self._gpu.reset(obs)

        # Reset action history
        if self._action_history is not None:
            self._action_history[:] = 0
            info["action_history"] = self._action_history.copy()

        return stacked, info

    def step(self, actions: np.ndarray) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, dict]:
        """Step all environments with frame skipping.

        Args:
            actions: (num_envs,) array of actions in [0, 6]

        Returns:
            observations: (num_envs, num_stack, H, W) tensor on GPU
            rewards: (num_envs,) float32 array
            terminated: (num_envs,) bool array
            truncated: (num_envs,) bool array (always False)
            info: Dictionary with per-env info arrays
        """
        # Map 7-action space to NES controller buttons
        raw_actions = self.ACTION_MAP[actions]

        # Frame skip with reward accumulation
        self._rewards[:] = 0
        self._terminated[:] = False

        for _ in range(self._frame_skip):
            # C++ step returns (rewards, terminated, truncated, info)
            rewards, term, trunc, info = self._vec.step(raw_actions)
            
            # Convert to numpy if needed
            rewards = np.asarray(rewards, dtype=np.float32)
            term = np.asarray(term, dtype=bool)
            
            self._rewards += rewards

            # Track terminations (auto-reset gives new obs)
            newly_terminated = term & ~self._terminated
            self._terminated |= term

            # Clear actions for terminated envs (they reset mid-skip)
            raw_actions = np.where(newly_terminated, 0, raw_actions)

            if self._terminated.all():
                break

        # Get observations from framebuffer (RGB slice)
        obs = self._obs_buffer.copy()

        # Reward shaping
        death_mask = self._terminated & ~np.asarray(info["flag_get"], dtype=bool)
        self._rewards[death_mask] += self._death_penalty
        self._rewards[np.asarray(info["flag_get"], dtype=bool)] += self._flag_bonus

        # GPU preprocessing
        stacked = self._gpu.process(obs)

        # Reset frame stacks for terminated envs
        self._gpu.reset_envs(obs, self._terminated)

        # Update action history
        if self._action_history is not None:
            # Shift history
            self._action_history[:, :-1, :] = self._action_history[:, 1:, :]
            # Add new action as one-hot
            self._action_history[:, -1, :] = 0
            for i, a in enumerate(actions):
                self._action_history[i, -1, a] = 1.0
            # Reset history for terminated envs
            self._action_history[self._terminated] = 0
            info["action_history"] = self._action_history.copy()

        return stacked, self._rewards.copy(), self._terminated.copy(), self._truncated, info

    def close(self):
        """Close the environment."""
        self._vec.close()


# =============================================================================
# PPO Actor-Critic Network
# =============================================================================


class PPONetwork(nn.Module):
    """Actor-Critic network with shared attention backbone for PPO.

    Includes built-in preprocessing (grayscale, resize, normalize) so the entire
    pipeline can be compiled with torch.compile.

    Uses the same DDQNBackbone as the DQN model:
    - 3 conv layers: 64×64 → 32×32 → 16×16 → 8×8
    - Self-attention over 8×8 grid (64 positions)
    - FC layers with LayerNorm
    - Optional action history input

    Then adds:
    - Policy head (actor): outputs action logits
    - Value head (critic): outputs state value estimate
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        num_actions: int,
        feature_dim: int = 512,
        dropout: float = 0.1,
        action_history_len: int = 0,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.action_history_len = action_history_len

        # Calculate action history dimension (flattened one-hot)
        action_history_dim = action_history_len * num_actions if action_history_len > 0 else 0

        # Shared attention backbone
        self.backbone = DDQNBackbone(
            input_shape=input_shape,
            feature_dim=feature_dim,
            dropout=dropout,
            action_history_dim=action_history_dim,
            embed_dim=32,
            num_heads=4,
        )

        # Policy head (actor)
        self.policy = nn.Sequential(
            layer_init(nn.Linear(feature_dim, 256)),
            nn.GELU(),
            layer_init(nn.Linear(256, num_actions), std=0.01),
        )

        # Value head (critic)
        self.value = nn.Sequential(
            layer_init(nn.Linear(feature_dim, 256)),
            nn.GELU(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

    def forward(self, x: torch.Tensor, action_history: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning policy logits and value estimate.

        Args:
            x: Observations (B, C, H, W) uint8 [0, 255]
            action_history: Optional action history (B, history_len, num_actions) one-hot

        Returns:
            policy_logits: (B, num_actions)
            value: (B,)
        """
        features = self.backbone(x, action_history)

        policy_logits = self.policy(features)
        value = self.value(features).squeeze(-1)

        return policy_logits, value

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get action, log prob, entropy, and value for PPO.

        Args:
            x: Observations (B, C, H, W) uint8 [0, 255]
            action: Optional actions to evaluate (for training)
            action_history: Optional action history (B, history_len, num_actions) one-hot

        Returns:
            action: Sampled or provided action (B,)
            log_prob: Log probability of action (B,)
            entropy: Policy entropy (B,)
            value: Value estimate (B,)
        """
        policy_logits, value = self.forward(x, action_history)
        probs = F.softmax(policy_logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value


# =============================================================================
# Rollout Buffer for PPO
# =============================================================================


@dataclass
class RolloutBuffer:
    """Buffer for storing rollout data for PPO updates.

    Stores complete trajectories for on-policy learning.
    All tensors are stored on GPU for faster processing.
    """

    obs: torch.Tensor  # (steps, envs, C, H, W)
    actions: torch.Tensor  # (steps, envs)
    log_probs: torch.Tensor  # (steps, envs)
    rewards: torch.Tensor  # (steps, envs)
    dones: torch.Tensor  # (steps, envs)
    values: torch.Tensor  # (steps, envs)
    action_history: torch.Tensor | None = None  # (steps, envs, history_len, num_actions)

    # Computed after rollout
    advantages: torch.Tensor | None = None
    returns: torch.Tensor | None = None

    @classmethod
    def create(
        cls,
        num_steps: int,
        num_envs: int,
        obs_shape: tuple[int, ...],
        device: str,
        action_history_len: int = 0,
        num_actions: int = 0,
    ) -> "RolloutBuffer":
        """Create an empty rollout buffer on GPU."""
        action_history = None
        if action_history_len > 0:
            action_history = torch.zeros(
                (num_steps, num_envs, action_history_len, num_actions),
                dtype=torch.float32,
                device=device,
            )
        return cls(
            obs=torch.zeros((num_steps, num_envs, *obs_shape), dtype=torch.uint8, device=device),
            actions=torch.zeros((num_steps, num_envs), dtype=torch.int64, device=device),
            log_probs=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            rewards=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            dones=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            values=torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device),
            action_history=action_history,
        )

    def compute_gae(self, next_value: torch.Tensor, gamma: float, gae_lambda: float) -> None:
        """Compute Generalized Advantage Estimation on GPU.

        Args:
            next_value: Value estimate of final next state (num_envs,)
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        """
        num_steps = self.rewards.shape[0]
        device = self.rewards.device

        self.advantages = torch.zeros_like(self.rewards)
        self.returns = torch.zeros_like(self.rewards)

        last_gae = torch.zeros(self.rewards.shape[1], device=device)

        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                next_non_terminal = 1.0 - self.dones[t]
                next_values = next_value
            else:
                next_non_terminal = 1.0 - self.dones[t]
                next_values = self.values[t + 1]

            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int) -> list[dict[str, torch.Tensor]]:
        """Get shuffled minibatches for PPO update.

        Args:
            batch_size: Size of each minibatch

        Returns:
            List of batches on GPU
        """
        num_steps, num_envs = self.rewards.shape
        total_size = num_steps * num_envs
        device = self.rewards.device

        # Flatten all data
        assert self.advantages is not None and self.returns is not None
        obs_flat = self.obs.reshape(total_size, *self.obs.shape[2:])
        actions_flat = self.actions.reshape(total_size)
        log_probs_flat = self.log_probs.reshape(total_size)
        advantages_flat = self.advantages.reshape(total_size)
        returns_flat = self.returns.reshape(total_size)
        values_flat = self.values.reshape(total_size)

        # Flatten action history if present
        action_history_flat = None
        if self.action_history is not None:
            action_history_flat = self.action_history.reshape(total_size, *self.action_history.shape[2:])

        # Normalize advantages
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (advantages_flat.std() + 1e-8)

        # Shuffle indices
        indices = torch.randperm(total_size, device=device)

        # Create batches
        batches = []
        for start in range(0, total_size, batch_size):
            end = min(start + batch_size, total_size)
            batch_indices = indices[start:end]

            batch = {
                "obs": obs_flat[batch_indices],
                "actions": actions_flat[batch_indices],
                "old_log_probs": log_probs_flat[batch_indices],
                "advantages": advantages_flat[batch_indices],
                "returns": returns_flat[batch_indices],
                "old_values": values_flat[batch_indices],
                "action_history": None,
            }
            if action_history_flat is not None:
                batch["action_history"] = action_history_flat[batch_indices]
            batches.append(batch)

        return batches


# =============================================================================
# PPO Metrics Schema
# =============================================================================


class PPOMetrics:
    """PPO-specific metrics for logging."""

    from mario_rl.metrics.schema import MetricDef
    from mario_rl.metrics.schema import MetricType

    EPISODES = MetricDef("episodes", MetricType.COUNTER)
    STEPS = MetricDef("steps", MetricType.COUNTER)
    REWARD = MetricDef("reward", MetricType.ROLLING)
    EPISODE_LENGTH = MetricDef("episode_length", MetricType.ROLLING)
    STEPS_PER_SEC = MetricDef("steps_per_sec", MetricType.GAUGE)

    X_POS = MetricDef("x_pos", MetricType.GAUGE)
    BEST_X = MetricDef("best_x", MetricType.GAUGE)
    BEST_X_EVER = MetricDef("best_x_ever", MetricType.GAUGE)
    WORLD = MetricDef("world", MetricType.GAUGE)
    STAGE = MetricDef("stage", MetricType.GAUGE)
    CURRENT_LEVEL = MetricDef("current_level", MetricType.TEXT)
    DEATHS = MetricDef("deaths", MetricType.COUNTER)
    FLAGS = MetricDef("flags", MetricType.COUNTER)
    SPEED = MetricDef("speed", MetricType.ROLLING)

    # PPO-specific
    POLICY_LOSS = MetricDef("policy_loss", MetricType.ROLLING)
    VALUE_LOSS = MetricDef("value_loss", MetricType.ROLLING)
    ENTROPY = MetricDef("entropy", MetricType.ROLLING)
    LOSS = MetricDef("loss", MetricType.ROLLING)
    GRAD_NORM = MetricDef("grad_norm", MetricType.ROLLING)
    CLIP_FRACTION = MetricDef("clip_fraction", MetricType.GAUGE)
    EXPLAINED_VAR = MetricDef("explained_var", MetricType.GAUGE)
    ENT_COEF = MetricDef("ent_coef", MetricType.GAUGE)
    ACTION_ENTROPY = MetricDef("action_entropy", MetricType.GAUGE)
    ACTION_DIST = MetricDef("action_dist", MetricType.TEXT)

    @classmethod
    def definitions(cls) -> list:
        return [
            cls.EPISODES,
            cls.STEPS,
            cls.REWARD,
            cls.EPISODE_LENGTH,
            cls.STEPS_PER_SEC,
            cls.X_POS,
            cls.BEST_X,
            cls.BEST_X_EVER,
            cls.WORLD,
            cls.STAGE,
            cls.CURRENT_LEVEL,
            cls.DEATHS,
            cls.FLAGS,
            cls.SPEED,
            cls.POLICY_LOSS,
            cls.VALUE_LOSS,
            cls.ENTROPY,
            cls.LOSS,
            cls.GRAD_NORM,
            cls.CLIP_FRACTION,
            cls.EXPLAINED_VAR,
            cls.ENT_COEF,
            cls.ACTION_ENTROPY,
            cls.ACTION_DIST,
        ]


# =============================================================================
# Main Training Loop
# =============================================================================


def get_device() -> str:
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


@click.command()
@click.option("--envs", "-n", default=16, help="Number of parallel environments")
@click.option("--steps", default=1_000_000, help="Total training steps")
@click.option("--lr", default=2.5e-4, help="Learning rate")
@click.option("--gamma", default=0.99, help="Discount factor")
@click.option("--gae-lambda", default=0.95, help="GAE lambda")
@click.option("--clip-eps", default=0.2, help="PPO clip epsilon")
@click.option("--clip-vloss", is_flag=True, default=True, help="Clip value loss")
@click.option("--ent-coef-start", default=0.01, help="Entropy coefficient (start)")
@click.option("--ent-coef-end", default=0.001, help="Entropy coefficient (end, for annealing)")
@click.option("--ent-anneal-steps", default=0, help="Steps to anneal entropy over (0 = use total steps)")
@click.option("--ent-anneal-schedule", default="cosine", type=click.Choice(["linear", "cosine"]), help="Entropy annealing schedule")
@click.option("--vf-coef", default=0.5, help="Value function coefficient")
@click.option("--max-grad-norm", default=0.5, help="Max gradient norm for clipping")
@click.option("--rollout-steps", default=128, help="Steps per rollout")
@click.option("--minibatch-size", default=256, help="Minibatch size for updates")
@click.option("--update-epochs", default=4, help="Number of epochs per update")
@click.option("--anneal-lr", is_flag=True, default=True, help="Anneal learning rate")
@click.option("--action-history-len", default=12, help="Action history length (0 to disable)")
@click.option("--level", default="sequential", help="Level mode: 'X,Y' for single, 'sequential', or 'random'")
@click.option("--use-rgb", is_flag=True, default=False, help="Use RGB observations instead of grayscale")
@click.option("--save-dir", default="checkpoints", help="Save directory")
def main(
    envs: int,
    steps: int,
    lr: float,
    gamma: float,
    gae_lambda: float,
    clip_eps: float,
    clip_vloss: bool,
    ent_coef_start: float,
    ent_coef_end: float,
    ent_anneal_steps: int,
    ent_anneal_schedule: str,
    vf_coef: float,
    max_grad_norm: float,
    rollout_steps: int,
    minibatch_size: int,
    update_epochs: int,
    anneal_lr: bool,
    action_history_len: int,
    level: str,
    use_rgb: bool,
    save_dir: str,
) -> None:
    """Train PPO with C++ threaded vectorized environments."""
    device = get_device()
    log(f"Device: {device}")
    log(f"Environments: {envs}")
    log(f"Total steps: {steps:,}")
    log(f"Rollout steps: {rollout_steps}")
    log(f"Batch size: {rollout_steps * envs}")
    log(f"Minibatch size: {minibatch_size}")
    log(f"Update epochs: {update_epochs}")

    # Parse level mode
    level_mode = LevelMode.SEQUENTIAL
    target = None
    if level.lower() == "sequential":
        level_mode = LevelMode.SEQUENTIAL
        log("Level mode: SEQUENTIAL (staggered start)")
    elif level.lower() == "random":
        level_mode = LevelMode.RANDOM
        log("Level mode: RANDOM")
    else:
        try:
            world, stage = map(int, level.split(","))
            level_mode = LevelMode.SINGLE
            target = (world, stage)
            log(f"Level mode: SINGLE ({world}-{stage})")
        except ValueError:
            log(f"Invalid level '{level}', using SEQUENTIAL")
            level_mode = LevelMode.SEQUENTIAL

    # Setup save dir
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = Path(save_dir) / f"vec_ppo_threaded_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Initialize metric loggers
    coord_logger = MetricLogger(
        source_id="coordinator",
        schema=CoordinatorMetrics,
        csv_path=run_dir / "coordinator.csv",
    )
    # Create per-environment loggers (each emulator thread is a "worker")
    worker_loggers = [
        MetricLogger(
            source_id=f"worker_{i}",
            schema=PPOMetrics,
            csv_path=run_dir / f"worker_{i}.csv",
        )
        for i in range(envs)
    ]

    # Create vectorized environment with GPU preprocessing
    obs_mode = "RGB" if use_rgb else "grayscale"
    log(f"Creating C++ VectorMarioEnv (parallel threads + C++ game logic, {obs_mode})...")
    vec_env = VectorMarioEnv(
        num_envs=envs,
        level_mode=level_mode,
        target=target,
        device=device,
        frame_skip=4,
        frame_stack=4,
        obs_size=64,
        death_penalty=-475.0,
        flag_bonus=500.0,
        action_history_len=action_history_len,
        use_rgb=use_rgb,
    )
    log(f"Observation space: {vec_env.single_observation_space}")
    log(f"Action space: {vec_env.single_action_space}")
    log(f"Action history length: {action_history_len}")

    obs_shape = vec_env.single_observation_space.shape
    num_actions = vec_env.single_action_space.n

    # Create model
    log("Creating PPO model with attention backbone...")
    set_skip_weight_init(False)
    model = PPONetwork(
        input_shape=obs_shape,
        num_actions=num_actions,
        feature_dim=512,
        dropout=0.1,
        action_history_len=action_history_len,
    ).to(device)
    log(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    log("Architecture: CNN(3 layers) → Self-Attention(8×8) → Policy/Value heads")
    if action_history_len > 0:
        log(f"Action history: {action_history_len} steps × {num_actions} actions")

    # Compile model for better performance
    try:
        model = torch.compile(model, mode="max-autotune", fullgraph=True)
        log("  ✓ Model compiled with torch.compile (reduce-overhead mode)")
    except Exception as e:
        log(f"  ⚠ Could not compile model: {e}")

    # Optimizer (fused=True for faster CUDA kernel)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5, fused=True)
    log("  ✓ Using fused Adam optimizer")

    # Compiled training step for faster updates
    def train_step(
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
        action_history: torch.Tensor | None,
        ent_coef: float,
        vf_coef: float,
        clip_eps: float,
        clip_vloss: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single PPO training step - compiled for performance."""
        # Forward pass
        _, new_log_prob, entropy, new_value = model.get_action_and_value(
            obs, actions, action_history=action_history
        )

        # Policy loss (clipped surrogate)
        log_ratio = new_log_prob - old_log_probs
        ratio = torch.exp(log_ratio)
        
        # Clip fraction for monitoring (detached, won't affect gradients)
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

        # Value loss
        if clip_vloss:
            v_loss_unclipped = (new_value - returns) ** 2
            v_clipped = old_values + torch.clamp(new_value - old_values, -clip_eps, clip_eps)
            v_loss_clipped = (v_clipped - returns) ** 2
            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
        else:
            v_loss = 0.5 * ((new_value - returns) ** 2).mean()

        # Entropy loss
        entropy_loss = entropy.mean()

        # Total loss
        loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

        return loss, pg_loss, v_loss, entropy_loss, clip_frac

    # Compile the training step
    try:
        compiled_train_step = torch.compile(train_step, mode="reduce-overhead")
        log("  ✓ Training step compiled with torch.compile")
        use_compiled_train_step = True
    except Exception as e:
        log(f"  ⚠ Could not compile training step: {e}")
        compiled_train_step = train_step
        use_compiled_train_step = False

    # Rollout buffer (on GPU)
    rollout = RolloutBuffer.create(
        rollout_steps,
        envs,
        obs_shape,
        device,
        action_history_len=action_history_len,
        num_actions=num_actions,
    )

    # Training state
    obs, info = vec_env.reset()  # obs is already on GPU
    
    # Save sample observations before training
    log("Saving sample observations...")
    import PIL.Image
    
    # Take one step to get varied observations across envs
    dummy_actions = np.zeros(envs, dtype=np.int64)
    obs_step, _, _, _, _ = vec_env.step(dummy_actions)
    
    # Get raw RGB frames from all envs (full resolution)
    all_rgb = vec_env._obs_buffer.copy()  # (num_envs, 240, 256, 3)
    
    # Save individual full-res RGB frames for each env
    for i in range(envs):
        img = PIL.Image.fromarray(all_rgb[i])
        img.save(run_dir / f"sample_env_{i}_rgb.png")
    log(f"  Saved {envs} individual RGB frames: sample_env_{{0..{envs-1}}}_rgb.png ({all_rgb[0].shape})")
    
    # Create a grid of all environments (full resolution RGB)
    # Arrange in rows of 4
    cols = min(4, envs)
    rows = (envs + cols - 1) // cols
    grid_h = rows * 240
    grid_w = cols * 256
    grid = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
    for i in range(envs):
        row = i // cols
        col = i % cols
        grid[row*240:(row+1)*240, col*256:(col+1)*256] = all_rgb[i]
    img_grid = PIL.Image.fromarray(grid)
    img_grid.save(run_dir / "sample_all_envs_rgb.png")
    log(f"  Saved grid of all envs: {run_dir / 'sample_all_envs_rgb.png'} ({grid.shape})")
    
    # Get processed stacked frame (env 0)
    processed = obs_step[0].cpu().numpy()  # (C, 64, 64) uint8 - C is 4 (gray) or 12 (RGB)
    
    if use_rgb:
        # RGB: (12, 64, 64) -> 4 RGB frames side-by-side
        # Reshape to (4, 3, 64, 64) then to (4, 64, 64, 3) for display
        num_frames = processed.shape[0] // 3
        frames = processed.reshape(num_frames, 3, 64, 64).transpose(0, 2, 3, 1)  # (4, 64, 64, 3)
        stacked_img = np.concatenate([frames[i] for i in range(num_frames)], axis=1)  # (64, 256, 3)
        img_stacked = PIL.Image.fromarray(stacked_img, mode='RGB')
    else:
        # Grayscale: (4, 64, 64) -> 4 grayscale frames side-by-side
        stacked_img = np.concatenate([processed[i] for i in range(processed.shape[0])], axis=1)  # (64, 256)
        img_stacked = PIL.Image.fromarray(stacked_img, mode='L')
    
    img_stacked.save(run_dir / "sample_processed_stacked.png")
    log(f"  Saved processed stacked frames: {run_dir / 'sample_processed_stacked.png'} ({processed.shape})")
    
    # Reset again for clean training start
    obs, info = vec_env.reset()
    
    total_steps = 0
    num_updates = 0
    episode_count = 0
    episode_rewards = np.zeros(envs)
    deaths = 0
    flags = 0

    # Per-env tracking (each emulator thread is a "worker")
    env_episodes = np.zeros(envs, dtype=np.int64)  # Episode count per env
    env_steps = np.zeros(envs, dtype=np.int64)     # Step count per env (cumulative)
    env_episode_steps = np.zeros(envs, dtype=np.int64)  # Steps in current episode (resets each episode)
    env_deaths = np.zeros(envs, dtype=np.int64)    # Death count per env
    env_flags = np.zeros(envs, dtype=np.int64)     # Flag count per env
    env_last_x_pos = np.zeros(envs, dtype=np.int64)  # X position at end of last episode per env
    # Initialize level from reset info (SEQUENTIAL mode starts envs at staggered levels)
    env_last_world = np.array(info["world"], dtype=np.int64)
    env_last_stage = np.array(info["stage"], dtype=np.int64)
    env_reward_history: list[deque[float]] = [deque(maxlen=50) for _ in range(envs)]
    env_speed_history: list[deque[float]] = [deque(maxlen=50) for _ in range(envs)]

    # Rolling stats (global)
    reward_history: deque[float] = deque(maxlen=100)
    x_pos_history: deque[float] = deque(maxlen=100)
    policy_loss_history: deque[float] = deque(maxlen=100)
    value_loss_history: deque[float] = deque(maxlen=100)
    entropy_history: deque[float] = deque(maxlen=100)
    loss_history: deque[float] = deque(maxlen=100)
    grad_norm_history: deque[float] = deque(maxlen=100)
    speed_history: deque[float] = deque(maxlen=100)

    # Best X tracking
    best_x_ever = 0  # Global best across all levels
    level_best_x: dict[str, int] = {}  # Best X per level (e.g., {"1-1": 3200, "1-2": 1500})
    action_counts = np.zeros(num_actions)  # Global action counts (for summary)
    env_action_counts = np.zeros((envs, num_actions))  # Per-env action counts
    current_lr = lr
    current_ent_coef = ent_coef_start
    
    # Track last completed episode's level for logging (global)
    last_world = 1
    last_stage = 1

    # Timing tracking
    rollout_time = 0.0
    update_time = 0.0
    sps = 0.0  # Steps per second (updated after each rollout)

    log(f"\nSaving to: {run_dir}")
    log("=" * 60)
    log("Starting PPO training with C++ VectorMarioEnv...")
    log("")
    start_time = time.time()

    # Calculate steps per update for progress tracking
    steps_per_update = rollout_steps * envs

    # Create progress bar
    pbar = tqdm(
        total=steps,
        desc="Training",
        unit="steps",
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
    )

    while total_steps < steps:
        rollout_start = time.time()
        # Anneal learning rate
        if anneal_lr:
            frac = 1.0 - total_steps / steps
            current_lr = lr * frac
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

        # Anneal entropy coefficient
        ent_anneal_total = ent_anneal_steps if ent_anneal_steps > 0 else steps
        ent_progress = min(1.0, total_steps / ent_anneal_total)
        if ent_anneal_schedule == "cosine":
            # Cosine annealing: slow start, fast middle, slow end
            current_ent_coef = ent_coef_end + 0.5 * (ent_coef_start - ent_coef_end) * (1 + math.cos(math.pi * ent_progress))
        else:
            # Linear annealing
            current_ent_coef = ent_coef_start + (ent_coef_end - ent_coef_start) * ent_progress

        # Collect rollout with sub-progress bar
        # saved_frames = steps * envs (frames we store after frame skip)
        # actual_frames = saved_frames * frame_skip (raw NES emulator frames)
        frame_skip = 4
        total_saved_frames = rollout_steps * envs
        saved_fps_str = ""
        actual_fps_str = ""
        rollout_pbar = tqdm(
            total=total_saved_frames,
            leave=False,
            dynamic_ncols=True,
            unit="f",
            bar_format="  Rollout: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
        )
        rollout_loop_start = time.time()
        for step in range(rollout_steps):
            # Update progress with rates
            elapsed = time.time() - rollout_loop_start
            if elapsed > 0 and step > 0:
                saved_collected = step * envs
                actual_collected = saved_collected * frame_skip
                saved_fps = saved_collected / elapsed
                actual_fps = actual_collected / elapsed
                saved_fps_str = f"{saved_fps:.0f}"
                actual_fps_str = f"{actual_fps:.0f}"
                rollout_pbar.bar_format = f"  Rollout: {{percentage:3.0f}}%|{{bar}}| {{n_fmt}}/{{total_fmt}} [{saved_fps_str} saved/s, {actual_fps_str} actual/s]"
            rollout_pbar.update(envs)
            rollout.obs[step] = obs

            # Prepare action history tensor
            action_history_t = None
            if action_history_len > 0 and "action_history" in info and rollout.action_history is not None:
                action_history_t = torch.from_numpy(info["action_history"]).to(device)
                rollout.action_history[step] = action_history_t

            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs, action_history=action_history_t)

            rollout.actions[step] = action
            rollout.log_probs[step] = log_prob
            rollout.values[step] = value

            # Track action distribution (global and per-env)
            actions_np = action.cpu().numpy()
            for i, a in enumerate(actions_np):
                action_counts[a] += 1
                env_action_counts[i, a] += 1

            # Step environment (obs is already on GPU)
            next_obs, rewards, terminateds, truncateds, info = vec_env.step(actions_np)
            dones = terminateds | truncateds

            rollout.rewards[step] = torch.from_numpy(rewards).to(device)
            rollout.dones[step] = torch.from_numpy(dones.astype(np.float32)).to(device)

            # Track episode stats
            episode_rewards += rewards
            env_steps += 1  # Increment step count for all envs (cumulative)
            env_episode_steps += 1  # Increment steps in current episode
            
            # Get final_info for terminated environments (contains pre-reset state)
            final_info_list = info.get("final_info", None)
            
            for i, done in enumerate(dones):
                if done:
                    episode_count += 1
                    env_episodes[i] += 1
                    ep_reward = episode_rewards[i]
                    reward_history.append(ep_reward)
                    env_reward_history[i].append(ep_reward)

                    # Use final_info for COMPLETED episode stats (pre-reset)
                    # This is the level the episode ended on, not the new level after reset
                    if final_info_list is not None and final_info_list[i] is not None:
                        fi = final_info_list[i]
                        x_pos = int(fi["x_pos"])
                        completed_world = int(fi["world"])
                        completed_stage = int(fi["stage"])
                        flag_get = bool(fi["flag_get"])
                    else:
                        # Fallback to current info if no final_info
                        x_pos = int(info["x_pos"][i])
                        completed_world = int(info["world"][i])
                        completed_stage = int(info["stage"][i])
                        flag_get = bool(info["flag_get"][i])
                    
                    game_time = int(info["time"][i])
                    
                    # Current level (after reset) for "where is worker now"
                    current_world = int(info["world"][i])
                    current_stage = int(info["stage"][i])
                    
                    # Track last COMPLETED level for logging
                    last_world = completed_world
                    last_stage = completed_stage
                    
                    # Reset per-env action counts when level changes
                    # This ensures action_dist is per-level, not cumulative across levels
                    if current_world != env_last_world[i] or current_stage != env_last_stage[i]:
                        env_action_counts[i] = 0
                    
                    # Track CURRENT level for worker display
                    env_last_world[i] = current_world
                    env_last_stage[i] = current_stage

                    # Track X position for this episode
                    env_last_x_pos[i] = x_pos
                    x_pos_history.append(x_pos)
                    
                    # Track best X per level (global across all workers)
                    level_key = f"{completed_world}-{completed_stage}"
                    prev_level_best = level_best_x.get(level_key, 0)
                    level_best_x[level_key] = max(prev_level_best, x_pos)
                    
                    # Track global best across all levels
                    was_best = x_pos > best_x_ever
                    best_x_ever = max(best_x_ever, x_pos)

                    time_spent = max(1, 400 - game_time)
                    speed = x_pos / time_spent
                    speed_history.append(speed)
                    env_speed_history[i].append(speed)

                    if ep_reward < -10:
                        deaths += 1
                        env_deaths[i] += 1
                    if flag_get:
                        flags += 1
                        env_flags[i] += 1
                        tqdm.write(
                            f"  🚩 FLAG! Env {i} completed {completed_world}-{completed_stage} | X: {x_pos} | Reward: {ep_reward:.0f} | Total flags: {flags}"
                        )
                    elif was_best and x_pos > 500:  # Only log significant new records
                        tqdm.write(f"  ⭐ NEW BEST! Env {i} on {completed_world}-{completed_stage} | X: {x_pos} | Reward: {ep_reward:.0f}")

                    # Log per-episode stats immediately (not waiting for rollout end)
                    # This ensures we capture every episode's x_pos, reward, etc.
                    logger = worker_loggers[i]
                    logger._counters["episodes"] = int(env_episodes[i])
                    logger._counters["steps"] = int(env_steps[i])
                    logger._counters["deaths"] = int(env_deaths[i])
                    logger._counters["flags"] = int(env_flags[i])

                    # Per-env action distribution (for the completed level)
                    env_action_probs = env_action_counts[i] / max(1, env_action_counts[i].sum())
                    env_action_entropy = float(-np.sum(env_action_probs * np.log(env_action_probs + 1e-10)) / np.log(num_actions))
                    env_action_dist_str = ",".join(f"{p*100:.1f}" for p in env_action_probs)

                    # Episode length (steps in this episode)
                    episode_length = int(env_episode_steps[i])

                    logger.gauge("steps_per_sec", sps if sps > 0 else 0)
                    logger.gauge("x_pos", x_pos)  # This episode's final X
                    logger.gauge("best_x", level_best_x.get(level_key, x_pos))  # Best X for this level
                    logger.gauge("best_x_ever", best_x_ever)
                    logger.gauge("world", completed_world)  # Level this episode was on
                    logger.gauge("stage", completed_stage)
                    logger.text("current_level", level_key)  # Level this episode was on
                    logger.gauge("action_entropy", env_action_entropy)
                    logger.text("action_dist", env_action_dist_str)

                    logger.observe("reward", ep_reward)  # This episode's reward
                    logger.observe("speed", speed)  # This episode's speed
                    logger.observe("episode_length", episode_length)  # Steps in this episode

                    logger.flush()

                    # Reset per-episode trackers
                    episode_rewards[i] = 0
                    env_episode_steps[i] = 0  # Reset episode step counter

            obs = next_obs

        rollout_pbar.close()
        total_steps += rollout_steps * envs
        rollout_time += time.time() - rollout_start
        update_start = time.time()

        # Compute advantages with GAE
        with torch.no_grad():
            action_history_t = None
            if action_history_len > 0 and "action_history" in info:
                action_history_t = torch.from_numpy(info["action_history"]).to(device)
            _, _, _, next_value = model.get_action_and_value(obs, action_history=action_history_t)

        rollout.compute_gae(next_value, gamma, gae_lambda)

        # PPO update with sub-progress bar
        clip_fractions = []
        num_batches = (rollout_steps * envs + minibatch_size - 1) // minibatch_size
        total_minibatches = update_epochs * num_batches

        update_pbar = tqdm(
            total=total_minibatches,
            desc="  Updating",
            leave=False,
            dynamic_ncols=True,
            unit="batch",
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} batches [{rate_fmt}]",
        )

        for _epoch in range(update_epochs):
            batches = rollout.get_batches(minibatch_size)

            for batch in batches:
                update_pbar.update(1)
                
                # Use compiled training step
                loss, pg_loss, v_loss, entropy_loss, clip_frac = compiled_train_step(
                    batch["obs"],
                    batch["actions"],
                    batch["old_log_probs"],
                    batch["advantages"],
                    batch["returns"],
                    batch["old_values"],
                    batch["action_history"],
                    current_ent_coef,
                    vf_coef,
                    clip_eps,
                    clip_vloss,
                )
                
                # Track clip fraction
                clip_fractions.append(clip_frac.item())

                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                # Track metrics
                policy_loss_history.append(pg_loss.item())
                value_loss_history.append(v_loss.item())
                entropy_history.append(entropy_loss.item())
                loss_history.append(loss.item())
                grad_norm_history.append(grad_norm.item())

        update_pbar.close()
        num_updates += 1
        update_time += time.time() - update_start

        # Compute explained variance
        with torch.no_grad():
            y_pred = rollout.values.flatten()
            assert rollout.returns is not None
            y_true = rollout.returns.flatten()
            var_y = y_true.var()
            explained_var = (1 - (y_true - y_pred).var() / (var_y + 1e-8)).item() if var_y > 0 else 0

        # Log metrics every update
        elapsed = time.time() - start_time
        sps = total_steps / elapsed

        roll_reward = float(np.mean(reward_history)) if reward_history else 0.0
        roll_x = float(np.mean(x_pos_history)) if x_pos_history else 0.0
        roll_policy_loss = float(np.mean(policy_loss_history)) if policy_loss_history else 0.0
        roll_value_loss = float(np.mean(value_loss_history)) if value_loss_history else 0.0
        roll_entropy = float(np.mean(entropy_history)) if entropy_history else 0.0
        roll_loss = float(np.mean(loss_history)) if loss_history else 0.0
        roll_grad_norm = float(np.mean(grad_norm_history)) if grad_norm_history else 0.0
        roll_speed = float(np.mean(speed_history)) if speed_history else 0.0

        # Global action stats (for summary display)
        action_probs = action_counts / max(1, action_counts.sum())

        # Note: Per-worker episode stats are now logged immediately when each episode ends
        # (inside the rollout loop), so we don't need to log them here again.

        # Coordinator metrics (training stats that are only available after PPO update)
        coord_logger._counters["update_count"] = num_updates
        coord_logger._counters["total_steps"] = total_steps
        coord_logger._counters["total_episodes"] = episode_count

        coord_logger.gauge("grads_per_sec", num_updates / elapsed if elapsed > 0 else 0)
        coord_logger.gauge("learning_rate", current_lr)
        coord_logger.gauge("avg_reward", roll_reward)
        coord_logger.gauge("avg_speed", roll_speed)
        coord_logger.gauge("avg_loss", roll_loss)
        coord_logger.gauge("clip_fraction", float(np.mean(clip_fractions)))
        coord_logger.gauge("explained_var", explained_var)
        coord_logger.gauge("ent_coef", current_ent_coef)
        coord_logger.gauge("best_x_ever", best_x_ever)

        coord_logger.observe("loss", roll_loss)
        coord_logger.observe("policy_loss", roll_policy_loss)
        coord_logger.observe("value_loss", roll_value_loss)
        coord_logger.observe("entropy", roll_entropy)
        coord_logger.observe("grad_norm", roll_grad_norm)

        coord_logger.flush()

        # Update progress bar
        pbar.update(steps_per_update)
        pbar.set_postfix(
            {
                "loss": f"{roll_loss:.3f}",
                "reward": f"{roll_reward:.1f}",
                "x": f"{roll_x:.0f}",
            }
        )

        # Detailed stats every 10 updates
        if num_updates % 10 == 0:
            # Timing breakdown
            total_compute = rollout_time + update_time
            rollout_pct = rollout_time / total_compute * 100 if total_compute > 0 else 0
            update_pct = update_time / total_compute * 100 if total_compute > 0 else 0

            tqdm.write("")
            tqdm.write(f"  📊 Update {num_updates} | Episodes: {episode_count} | Deaths: {deaths} | Flags: {flags}")
            tqdm.write(
                f"     Reward: {roll_reward:7.1f} | X: {roll_x:6.0f} | BestX: {best_x_ever:5.0f} | Speed: {roll_speed:.1f}"
            )
            tqdm.write(
                f"     Loss: {roll_loss:.4f} (π:{roll_policy_loss:.4f} v:{roll_value_loss:.4f}) | "
                f"Entropy: {roll_entropy:.3f} (coef:{current_ent_coef:.4f}) | Clip: {float(np.mean(clip_fractions)):.2f} | ExplVar: {explained_var:.2f}"
            )
            tqdm.write(
                f"     LR: {current_lr:.2e} | GradNorm: {roll_grad_norm:.2f} | "
                f"SPS: {sps:.0f} | Time split: {rollout_pct:.0f}% rollout / {update_pct:.0f}% update"
            )
            # Action distribution
            action_names = ["NOOP", "→", "→A", "→B", "→AB", "A", "←"]
            action_str = " ".join(f"{action_names[i]}:{action_probs[i]*100:.0f}%" for i in range(num_actions))
            tqdm.write(f"     Actions: {action_str}")

        # Save checkpoint
        if num_updates % 100 == 0:
            torch.save(model.state_dict(), run_dir / "weights.pt")

    # Final save
    torch.save(model.state_dict(), run_dir / "weights_final.pt")

    pbar.close()
    coord_logger.close()
    for logger in worker_loggers:
        logger.close()

    log("")
    log("=" * 60)
    log("Training complete!")
    log(f"Final rolling reward: {np.mean(reward_history):.1f}")
    log(f"Final rolling x_pos: {np.mean(x_pos_history):.1f}")
    log(f"Total flags captured: {flags}")
    log(f"Saved to: {run_dir}")
    log(f"View metrics with: uv run streamlit run mario_rl/dashboard/app.py -- --checkpoint {run_dir}")

    vec_env.close()


if __name__ == "__main__":
    main()
