#!/usr/bin/env python3
"""MuZero-style MCTS with learned dynamics model for SMB.

Three networks:
  - Representation h(obs, action_history) → (latent, gru_hidden)
  - Dynamics       g(latent, action, gru_hidden) → (latent', gru_hidden', reward, done_prob)
  - Prediction     f(latent, gru_hidden) → (policy, value)

MCTS expansion uses the dynamics model (pure GPU, no emulator).
The emulator is only used for commits (ground truth trajectory + training data).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
import random
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Callable
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import os
import sys

sys.path.insert(0, "vendor/fceumm-env")
if os.path.isdir("scripts"):
    sys.path.insert(0, "scripts")

from mario_single_env import MarioSingleEnv

# SMB level layout: (world, stage) -> (world, stage, area)
SMB_LEVELS = [
    (1, 1, 1), (1, 2, 3), (1, 3, 4), (1, 4, 5),  # World 1
    (2, 1, 1), (2, 2, 3), (2, 3, 4), (2, 4, 5),  # World 2
    (3, 1, 1), (3, 2, 2), (3, 3, 3), (3, 4, 4),  # World 3
    (4, 1, 1), (4, 2, 3), (4, 3, 4), (4, 4, 5),  # World 4
    (5, 1, 1), (5, 2, 2), (5, 3, 3), (5, 4, 4),  # World 5
    (6, 1, 1), (6, 2, 2), (6, 3, 3), (6, 4, 4),  # World 6
    (7, 1, 1), (7, 2, 3), (7, 3, 4), (7, 4, 5),  # World 7
    (8, 1, 1), (8, 2, 2), (8, 3, 3), (8, 4, 4),  # World 8
]


def get_level_data(world: int, stage: int) -> tuple[int, int, int]:
    if world < 1 or world > 8 or stage < 1 or stage > 4:
        return (1, 1, 1)
    idx = (world - 1) * 4 + (stage - 1)
    return SMB_LEVELS[idx]


ACTION_MAP = np.array([0, 128, 129, 130, 131, 1, 64], dtype=np.uint8)
NUM_ACTIONS = 7
DEFAULT_ROLLOUT_WEIGHTS = np.array([0.02, 0.20, 0.25, 0.20, 0.25, 0.06, 0.02], dtype=np.float64)

NES_HEIGHT = 240
NES_WIDTH = 256

def symlog_np(x: float) -> float:
    """Symlog for plain Python floats (data generation, no torch)."""
    sign = 1.0 if x >= 0 else -1.0
    return sign * math.log1p(abs(x))


@dataclass(frozen=True)
class Config:
    rom_path: str
    device: str = "cuda"
    use_rgb: bool = True
    obs_size: int = 64
    frame_stack: int = 4
    frame_skip: int = 4
    chunk_size: int = 10
    max_children: int = 7
    max_tree_nodes: int = 2000
    iterations_per_commit: int = 20
    rollout_depth: int = 30
    exploration_constant: float = 1.41
    discount: float = 0.997
    max_committed: int = 500
    timeout: float = 120.0
    checkpoint_every_px: int = 40
    max_retries: int = 100
    stall_threshold: int = 5
    rounds: int = 4
    min_train_epochs: int = 2
    max_train_epochs: int = 20
    patience: int = 25
    val_fraction: float = 0.1
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.1
    emu_every: int = 2  # legacy: fixed modulo schedule (ignored when adaptive)
    vs_tolerance: float = 200.0  # |V_pred - V_actual| within this = "close"
    min_emu_frac: float = 0.2   # always keep this fraction of rounds as emulator
    warmup_rounds: int = 2      # always emulator for first N rounds
    buffer_size: int = 50000
    dropout: float = 0.1
    action_history_len: int = 12
    seed: int = 42


@dataclass
class Checkpoint:
    emu_state: np.ndarray
    latent: np.ndarray
    gru_hidden: np.ndarray
    action_history: np.ndarray
    x_pos: int
    committed_at: int
    retries: int = 0


@dataclass
class MCTSNode:
    actions: list[int] = field(default_factory=list)
    parent: int = -1
    children: list[int] = field(default_factory=list)
    expansions_left: int = 0
    visits: int = 0
    total_value: float = 0.0
    emu_state: np.ndarray | None = None
    latent: np.ndarray | None = None
    gru_hidden: np.ndarray | None = None
    action_history: np.ndarray | None = None
    x_pos: int = 0
    terminal: bool = False
    flag_get: bool = False
    policy_prior: np.ndarray | None = None  # shape [7]
    predicted_reward: float = 0.0


@dataclass
class Sample:
    obs: np.ndarray  # uint8 [12, 64, 64]
    policy_target: np.ndarray  # float32 [7]
    value_target: float  # normalized to [-1, 1]


@dataclass
class TransitionSample:
    """Training sample for the dynamics model (unrolled sequence)."""
    obs: np.ndarray              # uint8 [12, 64, 64] — starting observation
    action_history: np.ndarray   # float32 [history_len, 7]
    actions: np.ndarray          # int64 [K] — sequence of actions taken
    rewards: np.ndarray          # float32 [K] — per-step rewards
    dones: np.ndarray            # float32 [K] — per-step done flags (0 or 1)
    policy_target: np.ndarray    # float32 [7] — MCTS policy at root
    value_target: float          # real-scale MC return (set retroactively)


@dataclass
class PendingSample:
    """Partial sample buffered during a run, before MC return is known."""
    obs: np.ndarray              # uint8 [12, 64, 64]
    action_history: np.ndarray   # float32 [history_len, 7]
    actions: np.ndarray          # int64 [K]
    rewards: np.ndarray          # float32 [K]
    dones: np.ndarray            # float32 [K]
    policy_target: np.ndarray    # float32 [7]
    chunk_return: float          # discounted return within this chunk
    predicted_value: float       # V(s) at commit time (for diagnostics)
    x_pos: int                   # x position at this state


@dataclass
class RunStats:
    level: tuple[int, int]
    flags: int = 0
    best_x: int = 0
    committed: int = 0
    env_steps: int = 0
    generated_samples: int = 0
    elapsed_s: float = 0.0
    dynamics_expansions: int = 0
    emulator_expansions: int = 0
    # V(s) diagnostics: predicted value vs actual MC return at each commit
    value_predictions: list[float] = field(default_factory=list)
    value_actuals: list[float] = field(default_factory=list)
    value_positions: list[int] = field(default_factory=list)


@dataclass
class TrainStats:
    policy_loss: float = 0.0
    value_loss: float = 0.0
    total_loss: float = 0.0
    batches: int = 0
    epochs: int = 0
    val_loss: float = 0.0
    stopped_early: bool = False


@dataclass
class AdaptiveScheduler:
    """Gradually shifts from emulator to dynamics rounds based on V(s) accuracy.

    Tracks the fraction of V(s) predictions that fall within ``tolerance`` of
    the actual Monte-Carlo return (computed during emulator rounds only).
    This *fraction_close* metric is mapped to a dynamics probability via a
    linear ramp:

        dyn_prob = clamp((frac_close - warmup_threshold) / (1 - warmup_threshold),
                         0, max_dyn_frac)

    The first ``warmup_rounds`` rounds are always emulator, and a minimum
    ``1 - max_dyn_frac`` fraction of rounds remain emulator so the replay
    buffer keeps receiving ground-truth data.
    """

    tolerance: float = 200.0
    warmup_rounds: int = 2
    warmup_threshold: float = 0.3
    max_dyn_frac: float = 0.8
    window_size: int = 500
    _preds: list[float] = field(default_factory=list)
    _actuals: list[float] = field(default_factory=list)

    # ── Public API ──────────────────────────────────────────────

    def record(self, predictions: list[float], actuals: list[float]) -> None:
        """Append V(s) prediction/actual pairs from an emulator round."""
        self._preds.extend(predictions)
        self._actuals.extend(actuals)
        if len(self._preds) > self.window_size:
            self._preds = self._preds[-self.window_size :]
            self._actuals = self._actuals[-self.window_size :]

    @property
    def fraction_close(self) -> float:
        """Fraction of stored predictions within ``tolerance`` of actual."""
        n = len(self._preds)
        if n == 0:
            return 0.0
        close = sum(
            1 for p, a in zip(self._preds, self._actuals)
            if abs(p - a) <= self.tolerance
        )
        return close / n

    @property
    def dynamics_probability(self) -> float:
        """Current probability of choosing a dynamics round."""
        fc = self.fraction_close
        if fc <= self.warmup_threshold:
            return 0.0
        raw = (fc - self.warmup_threshold) / (1.0 - self.warmup_threshold)
        return min(raw, self.max_dyn_frac)

    def should_use_dynamics(
        self, round_idx: int, rng: np.random.Generator,
    ) -> bool:
        """Decide whether ``round_idx`` should be a dynamics round."""
        if round_idx < self.warmup_rounds:
            return False
        dp = self.dynamics_probability
        if dp <= 0.0:
            return False
        return float(rng.random()) < dp


def print_vs_histogram(
    all_stats: list[dict],
    num_bins: int = 12,
    bar_width: int = 40,
) -> None:
    """Print an ASCII histogram of V(s) predicted vs actual, binned by x position.

    Each bin shows predicted (▓) and actual (░) mean values side by side.
    """
    if not all_stats:
        return

    positions: list[int] = []
    preds: list[float] = []
    actuals: list[float] = []
    for entry in all_stats:
        positions.extend(entry["positions"])
        preds.extend(entry["preds"])
        actuals.extend(entry["actuals"])

    if not positions:
        return

    pos_arr = np.array(positions)
    pred_arr = np.array(preds)
    actual_arr = np.array(actuals)

    lo, hi = int(pos_arr.min()), int(pos_arr.max())
    if hi <= lo:
        hi = lo + 1
    edges = np.linspace(lo, hi + 1, num_bins + 1)

    bin_preds: list[float] = []
    bin_actuals: list[float] = []
    bin_labels: list[str] = []
    bin_counts: list[int] = []

    for i in range(num_bins):
        mask = (pos_arr >= edges[i]) & (pos_arr < edges[i + 1])
        n = int(mask.sum())
        bin_counts.append(n)
        if n > 0:
            bin_preds.append(float(pred_arr[mask].mean()))
            bin_actuals.append(float(actual_arr[mask].mean()))
        else:
            bin_preds.append(0.0)
            bin_actuals.append(0.0)
        bin_labels.append(f"x{int(edges[i]):>5d}")

    all_vals = [abs(v) for v in bin_preds + bin_actuals if v != 0.0]
    max_abs = max(all_vals) if all_vals else 1.0

    print(f"  V(s) by position (n={len(positions)}):")
    print(f"  {'pos':>8s}  {'pred':>8s} {'actual':>8s} {'n':>4s}  histogram")
    print(f"  {'':>8s}  {'':>8s} {'':>8s} {'':>4s}  {'|':>{bar_width // 2}}{'':>{bar_width // 2}}")

    for i in range(num_bins):
        if bin_counts[i] == 0:
            continue
        p, a = bin_preds[i], bin_actuals[i]

        def _bar(val: float, ch: str) -> str:
            length = int(abs(val) / max_abs * (bar_width // 2))
            length = max(0, min(bar_width // 2, length))
            if val >= 0:
                left = " " * (bar_width // 2)
                right = ch * length + " " * (bar_width // 2 - length)
            else:
                pad = bar_width // 2 - length
                left = " " * pad + ch * length
                right = " " * (bar_width // 2)
            return left + "|" + right

        p_bar = _bar(p, "▓")
        a_bar = _bar(a, "░")
        print(f"  {bin_labels[i]:>8s}  {p:>8.1f} {a:>8.1f} {bin_counts[i]:>4d}  P{p_bar}")
        print(f"  {'':>8s}  {'':>8s} {'':>8s} {'':>4s}  A{a_bar}")


class FrameProcessor(nn.Module):
    """Convert RGBX env frames into RGB 64x64 uint8 tensors."""

    def __init__(self, size: int = 64):
        super().__init__()
        self.size = size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, 4) uint8 RGBX
        assert x.dtype == torch.uint8, f"Expected uint8, got {x.dtype}"
        x_rgb = x[:, :, :, :3].permute(0, 3, 1, 2).float()  # (B, 3, H, W)
        x_resized = F.interpolate(x_rgb, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return x_resized.clamp(0, 255).to(torch.uint8)  # (B, 3, 64, 64)


LATENT_DIM = 256
GRU_DIM = 64


class RepresentationNet(nn.Module):
    """h(obs, action_history) → (latent, gru_hidden_0).

    CNN encoder that maps a real observation into the latent space and
    initialises the GRU memory for subsequent dynamics steps.
    """

    def __init__(
        self,
        in_channels: int = 12,
        latent_dim: int = LATENT_DIM,
        gru_dim: int = GRU_DIM,
        num_actions: int = NUM_ACTIONS,
        action_history_len: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.gru_dim = gru_dim

        # Visual encoder (same backbone as before)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(64 * 8 * 8, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.drop = nn.Dropout(dropout)

        # Action history embedding
        self.ah_embed = nn.Sequential(
            nn.Linear(action_history_len * num_actions, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Dropout(dropout),
        )

        # Fuse visual + action history → latent + initial GRU hidden
        self.fuse = nn.Linear(latent_dim + 128, latent_dim)
        self.fuse_norm = nn.LayerNorm(latent_dim)
        self.gru_init = nn.Linear(latent_dim, gru_dim)

    def forward(
        self, obs_u8: torch.Tensor, action_history: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observation → (latent [B, latent_dim], gru_h0 [B, gru_dim])."""
        x = obs_u8.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc(x)))
        x = self.norm(x)

        ah = self.ah_embed(action_history.flatten(start_dim=1))
        fused = self.drop(F.relu(self.fuse(torch.cat([x, ah], dim=-1))))
        latent = self.fuse_norm(fused)
        gru_h = torch.tanh(self.gru_init(latent))
        return latent, gru_h


class DynamicsNet(nn.Module):
    """g(latent, action, gru_hidden) → (next_latent, next_gru_hidden, reward, done_logit).

    Residual MLP for the state delta + small GRU for loop-level memory.
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        gru_dim: int = GRU_DIM,
        num_actions: int = NUM_ACTIONS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.gru_dim = gru_dim

        # GRU cell: updates memory from (latent, action)
        self.gru_cell = nn.GRUCell(latent_dim + num_actions, gru_dim)

        # Residual MLP: computes state delta from (latent, action, gru_hidden)
        in_dim = latent_dim + num_actions + gru_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.ReLU(),
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.LayerNorm(latent_dim),
            nn.Dropout(dropout),
        )
        self.delta = nn.Linear(latent_dim, latent_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)

        # Reward and done heads
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim + gru_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.done_head = nn.Sequential(
            nn.Linear(latent_dim + gru_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        latent: torch.Tensor,
        action_onehot: torch.Tensor,
        gru_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single dynamics step.

        Returns (next_latent, next_gru_h, reward, done_logit).
        All shapes: (B, dim) except reward/done which are (B,).
        """
        la = torch.cat([latent, action_onehot], dim=-1)  # (B, latent+7)

        # Update GRU memory
        next_gru_h = self.gru_cell(la, gru_hidden)  # (B, gru_dim)

        # Residual state delta
        mlp_in = torch.cat([latent, action_onehot, next_gru_h], dim=-1)
        hidden = self.mlp(mlp_in)
        delta = self.delta(hidden)
        next_latent = self.latent_norm(latent + delta)  # residual!

        # Reward and done predictions
        combined = torch.cat([next_latent, next_gru_h], dim=-1)
        reward = self.reward_head(combined).squeeze(-1)  # (B,)
        done_logit = self.done_head(combined).squeeze(-1)  # (B,)

        return next_latent, next_gru_h, reward, done_logit

    def unroll(
        self,
        latent: torch.Tensor,
        actions_onehot: torch.Tensor,
        gru_hidden: torch.Tensor,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, torch.Tensor]:
        """Unroll K dynamics steps.

        Args:
            latent: (B, latent_dim) — starting state
            actions_onehot: (B, K, num_actions) — K actions to unroll
            gru_hidden: (B, gru_dim) — starting GRU state

        Returns:
            latents: list of K+1 tensors (B, latent_dim), starting from input
            gru_hiddens: list of K+1 tensors (B, gru_dim)
            rewards: (B, K) predicted rewards per step
            done_logits: (B, K) predicted done logits per step
        """
        k = actions_onehot.shape[1]
        latents = [latent]
        gru_hiddens = [gru_hidden]
        rewards_list = []
        dones_list = []

        for t in range(k):
            latent, gru_hidden, reward, done_logit = self(
                latent, actions_onehot[:, t], gru_hidden,
            )
            latents.append(latent)
            gru_hiddens.append(gru_hidden)
            rewards_list.append(reward)
            dones_list.append(done_logit)

        rewards = torch.stack(rewards_list, dim=1)  # (B, K)
        done_logits = torch.stack(dones_list, dim=1)  # (B, K)
        return latents, gru_hiddens, rewards, done_logits


class PredictionNet(nn.Module):
    """f(latent, gru_hidden) → (policy_logits, value).

    Lightweight heads that evaluate any latent state.
    """

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        gru_dim: int = GRU_DIM,
        num_actions: int = NUM_ACTIONS,
        dropout: float = 0.1,
    ):
        super().__init__()
        in_dim = latent_dim + gru_dim
        self.policy = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_actions),
        )
        self.value = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self, latent: torch.Tensor, gru_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (policy_logits [B, 7], value [B])."""
        combined = torch.cat([latent, gru_hidden], dim=-1)
        logits = self.policy(combined)
        value = self.value(combined).squeeze(-1)
        return logits, value


class PolicyValueNet(nn.Module):
    """Legacy CNN policy/value network - used when MuZeroMCTS is not yet available."""

    def __init__(self, in_channels: int = 12, feature_dim: int = 512, num_actions: int = NUM_ACTIONS):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)
        self.fc = nn.Linear(64 * 8 * 8, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)
        self.policy = nn.Linear(feature_dim, num_actions)
        self.value = nn.Linear(feature_dim, 1)

    def forward(self, obs_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = obs_u8.float() / 255.0
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.flatten(1)
        x = F.relu(self.fc(x))
        x = self.norm(x)
        logits = self.policy(x)
        value = torch.tanh(self.value(x)).squeeze(-1)
        return logits, value


class MuZeroNetworks(nn.Module):
    """Container for all three MuZero networks.

    Internally, value and reward predictions live in **symlog space**
    (sign-preserving log compression) for stable training.  All public
    methods that return values or rewards convert back to real scale so
    callers never need to think about the transform.
    """

    def __init__(
        self,
        in_channels: int = 12,
        latent_dim: int = LATENT_DIM,
        gru_dim: int = GRU_DIM,
        num_actions: int = NUM_ACTIONS,
        action_history_len: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.representation = RepresentationNet(
            in_channels=in_channels,
            latent_dim=latent_dim,
            gru_dim=gru_dim,
            num_actions=num_actions,
            action_history_len=action_history_len,
            dropout=dropout,
        )
        self.dynamics = DynamicsNet(
            latent_dim=latent_dim,
            gru_dim=gru_dim,
            num_actions=num_actions,
            dropout=dropout,
        )
        self.prediction = PredictionNet(
            latent_dim=latent_dim,
            gru_dim=gru_dim,
            num_actions=num_actions,
            dropout=dropout,
        )
        self.latent_dim = latent_dim
        self.gru_dim = gru_dim
        self.num_actions = num_actions

    # ------------------------------------------------------------------
    # Symlog / symexp — internal compression used for value & reward
    #   symlog(x) = sign(x) * ln(|x| + 1)
    #   symexp(x) = sign(x) * (exp(|x|) - 1)
    # ------------------------------------------------------------------

    @staticmethod
    def symlog(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * torch.log1p(torch.abs(x))

    @staticmethod
    def symexp(x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)

    # ------------------------------------------------------------------
    # Public inference helpers — return real-scale values
    # ------------------------------------------------------------------

    def predict_real(
        self, latent: torch.Tensor, gru_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prediction net → (policy_logits [B,A], value_real [B])."""
        logits, val_symlog = self.prediction(latent, gru_hidden)
        return logits, self.symexp(val_symlog)

    def dynamics_step_real(
        self, latent: torch.Tensor, action_oh: torch.Tensor,
        gru_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dynamics net → (next_latent, next_gru, reward_real, done_logit)."""
        nl, ng, r_symlog, d = self.dynamics(latent, action_oh, gru_hidden)
        return nl, ng, self.symexp(r_symlog), d

    # ------------------------------------------------------------------
    # Loss computation — targets are real-scale, symlog applied internally
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute MuZero loss components for a batch.

        All targets in *batch* are in **real scale** — this method applies
        symlog internally where needed.

        Loss components:
          - policy_loss: cross-entropy on MCTS visit-count policy
          - value_loss: MSE on symlog(MC return) at root state
          - dynamics_loss: reward prediction + done prediction (no latent
            consistency — the latent space self-organises through
            value/policy gradients, as in the original MuZero)

        Returns (policy_loss, value_loss, dynamics_loss, total_loss).
        """
        obs = batch["obs"]
        ah = batch["action_history"]
        actions = batch["actions"]
        rewards = batch["rewards"]           # real scale
        dones = batch["dones"]
        pol_t = batch["policy_target"]
        val_t = batch["value_target"]        # real scale (MC return)

        device = obs.device
        _, k = actions.shape

        # --- Representation: encode root observation ---
        latent, gru_h = self.representation(obs, ah)

        # --- Prediction loss at root (symlog space) ---
        logits, val_p = self.prediction(latent, gru_h)  # val_p in symlog
        log_probs = F.log_softmax(logits, dim=-1)
        policy_loss = -(pol_t * log_probs).sum(dim=-1).mean()
        value_loss = F.mse_loss(val_p, self.symlog(val_t))

        # --- Unrolled dynamics: reward + done prediction ---
        actions_oh = F.one_hot(actions, NUM_ACTIONS).float()
        _, _, pred_rewards, pred_done_logits = \
            self.dynamics.unroll(latent, actions_oh, gru_h)

        rewards_symlog = self.symlog(rewards)

        # Mask: 1.0 up to and including first done, 0.0 after
        cumulative_done = dones.cumsum(dim=1)
        alive_mask = (cumulative_done <= 1.0).float()

        reward_loss = torch.tensor(0.0, device=device)
        done_loss = torch.tensor(0.0, device=device)
        valid_steps = alive_mask.sum().clamp(min=1.0)

        for t in range(k):
            mask_t = alive_mask[:, t]
            if mask_t.sum() == 0:
                break

            per_sample_rew = (pred_rewards[:, t] - rewards_symlog[:, t]) ** 2
            reward_loss = reward_loss + (per_sample_rew * mask_t).sum()

            per_sample_done = F.binary_cross_entropy_with_logits(
                pred_done_logits[:, t], dones[:, t], reduction="none",
            )
            done_loss = done_loss + (per_sample_done * mask_t).sum()

        reward_loss = reward_loss / valid_steps
        done_loss = done_loss / valid_steps

        dynamics_loss = reward_loss + 0.5 * done_loss
        total_loss = policy_loss + value_loss + dynamics_loss

        return policy_loss, value_loss, dynamics_loss, total_loss


class ReplayBuffer:
    """Replay buffer for MuZero transition samples (dynamics training)."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data: list[TransitionSample] = []
        self.pos = 0

    def __len__(self) -> int:
        return len(self.data)

    def add(self, sample: TransitionSample) -> None:
        if len(self.data) < self.capacity:
            self.data.append(sample)
        else:
            self.data[self.pos] = sample
        self.pos = (self.pos + 1) % self.capacity

    def sample_indices(self, batch_size: int) -> np.ndarray:
        return np.random.randint(0, len(self.data), size=batch_size, dtype=np.int64)

    def make_muzero_batch(
        self, indices: np.ndarray, device: torch.device, chunk_size: int = 10,
    ) -> dict[str, torch.Tensor]:
        samples = [self.data[i] for i in indices]
        k = chunk_size
        obs = np.stack([s.obs for s in samples], axis=0)
        ah = np.stack([s.action_history for s in samples], axis=0)
        pol_t = np.stack([s.policy_target for s in samples], axis=0)
        val_t = np.array([s.value_target for s in samples], dtype=np.float32)

        actions_list = []
        rewards_list = []
        dones_list = []
        for s in samples:
            act = np.array(s.actions, dtype=np.int64)
            rew = np.array(s.rewards, dtype=np.float32)
            d = np.array(s.dones, dtype=np.float32)
            n = len(act)
            if n < k:
                act = np.pad(act, (0, k - n), constant_values=0)
                rew = np.pad(rew, (0, k - n), constant_values=0.0)
                d = np.pad(d, (0, k - n), constant_values=1.0)
            else:
                act, rew, d = act[:k], rew[:k], d[:k]
            actions_list.append(act)
            rewards_list.append(rew)
            dones_list.append(d)
        actions = np.stack(actions_list, axis=0)
        rewards = np.stack(rewards_list, axis=0)
        dones = np.stack(dones_list, axis=0)
        return {
            "obs": torch.from_numpy(obs).to(device=device, dtype=torch.uint8),
            "action_history": torch.from_numpy(ah).to(device=device, dtype=torch.float32),
            "actions": torch.from_numpy(actions).to(device=device, dtype=torch.int64),
            "rewards": torch.from_numpy(rewards).to(device=device, dtype=torch.float32),
            "dones": torch.from_numpy(dones).to(device=device, dtype=torch.float32),
            "policy_target": torch.from_numpy(pol_t).to(device=device, dtype=torch.float32),
            "value_target": torch.from_numpy(val_t).to(device=device, dtype=torch.float32),
        }


class MarioEnvAdapter:
    """Thin wrapper around MarioSingleEnv for MCTS control.

    MarioSingleEnv handles snapshot caching in C++; no Python-side frame stack.
    """

    def __init__(self, cfg: Config, level: tuple[int, int]):
        self.cfg = cfg
        self.level = level
        world, stage = level
        self.env = MarioSingleEnv(cfg.rom_path)
        # reset() will warm_up on first call, then use cached snapshot
        self.env.reset(world, stage)
        self.processor = FrameProcessor(cfg.obs_size)
        self.action_history = np.zeros(
            (cfg.action_history_len, NUM_ACTIONS), dtype=np.float32
        )

    def close(self) -> None:
        pass  # MarioSingleEnv cleans up in destructor

    def reset(self) -> int:
        world, stage = self.level
        # reset() uses cached snapshot for fast resets
        self.env.reset(world, stage)
        self.action_history.fill(0.0)
        return int(self.env.x_pos)

    def capture_single_frame(self) -> np.ndarray:
        self.env.render_screen()
        scr = self.env.screen_buffer()  # (240, 256, 4)
        scr_t = torch.from_numpy(np.expand_dims(scr, 0))
        proc = self.processor(scr_t)[0]
        return proc.cpu().numpy()

    def current_action_history(self) -> np.ndarray:
        return self.action_history.copy()

    def load_action_history(self, ah: np.ndarray) -> None:
        self.action_history[:] = ah[: self.cfg.action_history_len]

    @staticmethod
    def flatten_frame_stack(frame_stack: np.ndarray) -> np.ndarray:
        """(frame_stack, 3, H, W) -> (frame_stack*3, H, W) uint8."""
        return frame_stack.reshape(-1, frame_stack.shape[2], frame_stack.shape[3]).astype(np.uint8)

    def dump_state(self) -> np.ndarray:
        return np.array(self.env.save_state(), dtype=np.uint8, copy=True)

    def load_state(self, state: np.ndarray) -> None:
        self.env.load_state(state)

    def step_action(self, action_idx: int) -> tuple[float, bool, bool, int]:
        r, term, flag, x = self.env.step(action_idx, self.cfg.frame_skip)
        self._update_action_history(action_idx)
        return float(r), bool(term), bool(flag), int(x)

    def step_action_render(self, action_idx: int) -> tuple[float, bool, bool, int, np.ndarray]:
        r, term, flag, x = self.env.step_render(action_idx, self.cfg.frame_skip)
        self._update_action_history(action_idx)
        frame = self.capture_single_frame()
        return float(r), bool(term), bool(flag), int(x), frame

    def _update_action_history(self, action_idx: int) -> None:
        self.action_history = np.roll(self.action_history, -1, axis=0)
        self.action_history[-1] = 0.0
        self.action_history[-1, action_idx] = 1.0


class MuZeroMCTS:
    """MuZero-style MCTS: dynamics model for expansion, emulator for commits."""

    def __init__(
        self, cfg: Config, env: MarioEnvAdapter,
        networks: MuZeroNetworks | None, device: torch.device,
    ):
        self.cfg = cfg
        self.env = env
        self.networks = networks
        self.device = device
        self.rng = np.random.default_rng(cfg.seed)

        self.nodes: list[MCTSNode] = []
        self.free_list: list[int] = []
        self.root = 0

        self.checkpoints: list[Checkpoint] = []
        self.last_cp_x = 0
        self.commits_since_progress = 0
        self.total_committed = 0
        self.total_env_steps = 0
        self.best_x = 0
        self.done = False
        self.flag = False
        self.samples_generated = 0
        self.dynamics_expansions = 0
        self.emulator_expansions = 0
        # Pending samples grouped into segments (split at backtrack points).
        # Each segment is a consecutive forward run; MC returns are computed
        # independently per segment.
        self.pending_segments: list[list[PendingSample]] = [[]]

    # --- Node management ---

    def allocate_node(self) -> int:
        if self.free_list:
            idx = self.free_list.pop()
            self.nodes[idx] = MCTSNode()
            return idx
        self.nodes.append(MCTSNode())
        return len(self.nodes) - 1

    def free_subtree(self, node_idx: int) -> None:
        stack = [node_idx]
        while stack:
            ni = stack.pop()
            node = self.nodes[ni]
            stack.extend(node.children)
            self.nodes[ni] = MCTSNode()
            self.free_list.append(ni)

    # --- Representation: encode real observation into latent space ---

    def _encode_observation(self) -> tuple[np.ndarray, np.ndarray]:
        """Encode current emulator state into (latent, gru_hidden) numpy arrays."""
        if self.networks is None:
            return (
                np.zeros(LATENT_DIM, dtype=np.float32),
                np.zeros(GRU_DIM, dtype=np.float32),
            )
        initial_frame = self.env.capture_single_frame()
        frame_stack = np.stack([initial_frame] * self.cfg.frame_stack, axis=0)
        obs = MarioEnvAdapter.flatten_frame_stack(frame_stack)
        ah = self.env.current_action_history()
        with torch.no_grad():
            obs_t = torch.from_numpy(obs[None, ...]).to(self.device, dtype=torch.uint8)
            ah_t = torch.from_numpy(ah[None, ...]).to(self.device, dtype=torch.float32)
            latent, gru_h = self.networks.representation(obs_t, ah_t)
            return latent[0].cpu().numpy(), gru_h[0].cpu().numpy()

    # --- Dynamics: expand nodes in latent space ---

    def _dynamics_step(
        self, latent: np.ndarray, action: int, gru_hidden: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Single dynamics step: (latent, action, gru) → (next_latent, next_gru, reward, done_prob)."""
        assert self.networks is not None
        with torch.no_grad():
            lat_t = torch.from_numpy(latent[None, ...]).to(self.device, dtype=torch.float32)
            gru_t = torch.from_numpy(gru_hidden[None, ...]).to(self.device, dtype=torch.float32)
            act_oh = torch.zeros(1, NUM_ACTIONS, device=self.device)
            act_oh[0, action] = 1.0
            nl, ng, r, d = self.networks.dynamics(lat_t, act_oh, gru_t)
            return (
                nl[0].cpu().numpy(),
                ng[0].cpu().numpy(),
                float(r[0].item()),
                float(torch.sigmoid(d[0]).item()),
            )

    def _dynamics_expand_chunk(
        self, latent: np.ndarray, actions: list[int], gru_hidden: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Expand a full chunk through dynamics. Returns (final_latent, final_gru, total_reward, max_done_prob)."""
        total_reward = 0.0
        max_done = 0.0
        for a in actions:
            latent, gru_hidden, r, d = self._dynamics_step(latent, a, gru_hidden)
            total_reward += r
            max_done = max(max_done, d)
        return latent, gru_hidden, total_reward, max_done

    # --- Prediction: policy/value from latent ---

    def _predict(
        self, latent: np.ndarray, gru_hidden: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Get (policy_probs, value) from prediction network."""
        if self.networks is None:
            p = DEFAULT_ROLLOUT_WEIGHTS / DEFAULT_ROLLOUT_WEIGHTS.sum()
            return p.astype(np.float32), 0.0
        with torch.no_grad():
            lat_t = torch.from_numpy(latent[None, ...]).to(self.device, dtype=torch.float32)
            gru_t = torch.from_numpy(gru_hidden[None, ...]).to(self.device, dtype=torch.float32)
            logits, value = self.networks.prediction(lat_t, gru_t)
            probs = F.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float32)
            return probs, float(value[0].item())

    # --- Emulator-based chunk execution (only for commits + training data) ---

    def _execute_chunk_emulator(
        self, actions: list[int], render: bool = False,
    ) -> tuple[float, int, bool, bool, list[np.ndarray]]:
        """Execute chunk on the real emulator. For commits and training data."""
        total_reward = 0.0
        x_pos = 0
        terminated = False
        flag_get = False
        step_frames: list[np.ndarray] = []

        for a in actions:
            if render:
                r, term, flag, x, frame = self.env.step_action_render(a)
                step_frames.append(frame)
            else:
                r, term, flag, x = self.env.step_action(a)
            total_reward += r
            x_pos = x
            self.total_env_steps += 1
            if term:
                terminated = True
                flag_get = flag
                break

        return total_reward, x_pos, terminated, flag_get, step_frames

    # --- MCTS helpers ---

    def _sample_chunk(self, policy_probs: np.ndarray | None) -> list[int]:
        if policy_probs is None:
            p = DEFAULT_ROLLOUT_WEIGHTS / DEFAULT_ROLLOUT_WEIGHTS.sum()
        else:
            p = np.clip(policy_probs.astype(np.float64), 1e-8, None)
            p = p / p.sum()
        return [int(self.rng.choice(NUM_ACTIONS, p=p)) for _ in range(self.cfg.chunk_size)]

    def _chunk_prior(self, chunk: Iterable[int], probs: np.ndarray | None) -> float:
        if probs is None:
            return 1.0 / NUM_ACTIONS
        vals = [float(probs[a]) for a in chunk]
        return float(np.mean(vals)) if vals else 1.0 / NUM_ACTIONS

    def _select_child_puct(self, node_idx: int) -> int:
        node = self.nodes[node_idx]
        if node.policy_prior is None and node.latent is not None and node.gru_hidden is not None:
            policy, _ = self._predict(node.latent, node.gru_hidden)
            node.policy_prior = policy
        parent_visits = max(1, node.visits)
        sqrt_parent = math.sqrt(float(parent_visits))
        best_child = -1
        best_score = -1e30
        for ci in node.children:
            child = self.nodes[ci]
            n = max(1, child.visits)
            q = child.total_value / float(n)
            prior = self._chunk_prior(child.actions, node.policy_prior)
            u = self.cfg.exploration_constant * prior * sqrt_parent / (1.0 + float(child.visits))
            score = q + u
            if score > best_score:
                best_score = score
                best_child = ci
        return best_child

    @staticmethod
    def _normalize_value(v: float) -> float:
        return float(np.tanh(v / 200.0))

    def _backprop(self, path: list[int], value: float) -> None:
        for pi in path:
            node = self.nodes[pi]
            node.visits += 1
            node.total_value += value

    def _subtree_best_x(self, node_idx: int) -> int:
        best = self.nodes[node_idx].x_pos
        stack = list(self.nodes[node_idx].children)
        while stack:
            ci = stack.pop()
            child = self.nodes[ci]
            if child.x_pos > best:
                best = child.x_pos
            stack.extend(child.children)
        return best

    def _tree_live_nodes(self) -> int:
        return len(self.nodes) - len(self.free_list)

    # --- Initialize ---

    def initialize(self) -> None:
        x_pos = self.env.reset()
        action_history = self.env.current_action_history()
        state = self.env.dump_state()
        latent, gru_h = self._encode_observation()

        self.nodes.clear()
        self.free_list.clear()
        self.root = self.allocate_node()
        root = self.nodes[self.root]
        root.parent = -1
        root.x_pos = x_pos
        root.emu_state = state
        root.latent = latent
        root.gru_hidden = gru_h
        root.action_history = action_history
        root.expansions_left = self.cfg.max_children

        self.checkpoints = [Checkpoint(
            emu_state=state.copy(),
            latent=latent.copy(),
            gru_hidden=gru_h.copy(),
            action_history=action_history.copy(),
            x_pos=x_pos,
            committed_at=0,
            retries=0,
        )]
        self.last_cp_x = x_pos
        self.commits_since_progress = 0
        self.total_committed = 0
        self.total_env_steps = 0
        self.best_x = x_pos
        self.done = False
        self.flag = False
        self.samples_generated = 0
        self.dynamics_expansions = 0
        self.emulator_expansions = 0
        self.pending_segments = [[]]

    # --- Training sample generation ---

    def _add_pending_sample(self) -> None:
        """Buffer a partial sample at commit time (value target set later).

        Replays the best child's chunk on the real emulator to collect
        (obs, actions, rewards, dones) for dynamics training.
        The value_target (MC return) is computed retroactively after the
        full level run completes.
        """
        root = self.nodes[self.root]
        if root.visits <= 0 or root.emu_state is None:
            return
        if not root.children:
            return

        # MCTS policy from visit counts
        policy = np.zeros(NUM_ACTIONS, dtype=np.float32)
        total_child_visits = 0
        for ci in root.children:
            child = self.nodes[ci]
            if not child.actions:
                continue
            policy[child.actions[0]] += float(child.visits)
            total_child_visits += child.visits
        if total_child_visits > 0:
            policy /= float(total_child_visits)
        else:
            policy[:] = 1.0 / NUM_ACTIONS

        # Get predicted V(s) at this state for diagnostics
        predicted_value = 0.0
        if self.networks is not None and root.latent is not None and root.gru_hidden is not None:
            _, predicted_value = self._predict(root.latent, root.gru_hidden)

        best_child_idx = max(root.children, key=lambda ci: self.nodes[ci].visits)
        best_child = self.nodes[best_child_idx]

        # Capture root observation
        self.env.load_state(root.emu_state)
        self.env.load_action_history(root.action_history)
        initial_frame = self.env.capture_single_frame()
        frame_stack = np.stack([initial_frame] * self.cfg.frame_stack, axis=0)
        root_obs = MarioEnvAdapter.flatten_frame_stack(frame_stack)

        # Replay chunk to get per-step data
        k = len(best_child.actions)
        actions_arr = np.array(best_child.actions, dtype=np.int64)
        rewards_arr = np.zeros(k, dtype=np.float32)
        dones_arr = np.zeros(k, dtype=np.float32)

        for i, action in enumerate(best_child.actions):
            r, term, flag, x, _ = self.env.step_action_render(action)
            rewards_arr[i] = r
            dones_arr[i] = 1.0 if term else 0.0
            self.total_env_steps += 1
            if term:
                for j in range(i + 1, k):
                    rewards_arr[j] = 0.0
                    dones_arr[j] = 1.0
                break

        # Compute within-chunk discounted return
        gamma = self.cfg.discount
        chunk_return = 0.0
        for i in reversed(range(k)):
            chunk_return = float(rewards_arr[i]) + gamma * chunk_return

        self.pending_segments[-1].append(PendingSample(
            obs=root_obs,
            action_history=root.action_history.astype(np.float32),
            actions=actions_arr,
            rewards=rewards_arr,
            dones=dones_arr,
            policy_target=policy,
            chunk_return=chunk_return,
            predicted_value=predicted_value,
            x_pos=root.x_pos,
        ))
        self.samples_generated += 1

    def _finalize_samples(
        self, buffer: ReplayBuffer, stats: RunStats,
    ) -> None:
        """Compute retroactive MC returns and add samples to replay buffer.

        Each segment (split at backtrack points) gets its own backward pass:
          G_i = chunk_return_i + gamma^k * G_{i+1}
        where G_N = 0 at the end of each segment and k = chunk_size.

        Also records V(s) predictions vs actual returns for diagnostics.
        """
        gamma = self.cfg.discount
        k = self.cfg.chunk_size
        gamma_k = gamma ** k

        for segment in self.pending_segments:
            if not segment:
                continue

            mc_return = 0.0
            for i in reversed(range(len(segment))):
                ps = segment[i]
                mc_return = ps.chunk_return + gamma_k * mc_return

                buffer.add(TransitionSample(
                    obs=ps.obs,
                    action_history=ps.action_history,
                    actions=ps.actions,
                    rewards=ps.rewards,
                    dones=ps.dones,
                    policy_target=ps.policy_target,
                    value_target=mc_return,
                ))

                stats.value_predictions.append(ps.predicted_value)
                stats.value_actuals.append(mc_return)
                stats.value_positions.append(ps.x_pos)

        self.pending_segments = [[]]

    # --- Backtracking ---

    def _handle_backtrack(self) -> tuple[np.ndarray, np.ndarray]:
        """Backtrack to checkpoint. Returns (latent, gru_hidden).

        Starts a new pending-sample segment so MC returns don't chain
        across the backtrack boundary.
        """
        self.pending_segments.append([])
        if not self.checkpoints:
            return self._encode_observation()
        cp = self.checkpoints[-1]
        cp.retries += 1
        if cp.retries > self.cfg.max_retries:
            if len(self.checkpoints) > 1:
                self.checkpoints.pop()
                cp = self.checkpoints[-1]
            else:
                self.checkpoints[0].retries = 0
                cp = self.checkpoints[0]
        self.env.load_state(cp.emu_state)
        self.env.load_action_history(cp.action_history)
        self.total_committed = cp.committed_at
        self.last_cp_x = cp.x_pos
        self.commits_since_progress = 0
        return cp.latent.copy(), cp.gru_hidden.copy()

    def _rebuild_tree(self, latent: np.ndarray, gru_hidden: np.ndarray) -> None:
        state = self.env.dump_state()
        action_history = self.env.current_action_history()
        x_pos = self.env.env.x_pos
        self.nodes.clear()
        self.free_list.clear()
        self.root = self.allocate_node()
        root = self.nodes[self.root]
        root.parent = -1
        root.x_pos = x_pos
        root.emu_state = state
        root.latent = latent
        root.gru_hidden = gru_hidden
        root.action_history = action_history
        root.expansions_left = self.cfg.max_children

    # --- Commit ---

    def _do_commit(self, buffer: ReplayBuffer, use_network: bool) -> None:
        root = self.nodes[self.root]
        if not root.children:
            lat, gru = self._handle_backtrack()
            self._rebuild_tree(lat, gru)
            return

        # Only collect training samples during emulator rounds
        # (dynamics-round policies are self-reinforcing and low quality)
        if not use_network:
            self._add_pending_sample()

        best_child = max(root.children, key=lambda ci: self.nodes[ci].visits)
        old_x = root.x_pos

        for ci in list(root.children):
            if ci != best_child:
                self.free_subtree(ci)

        chosen = self.nodes[best_child]
        self.root = best_child
        chosen.parent = -1
        self.total_committed += len(chosen.actions)
        self.best_x = max(self.best_x, chosen.x_pos)

        assert root.emu_state is not None and root.action_history is not None
        self.env.load_state(root.emu_state)
        self.env.load_action_history(root.action_history)
        _, real_x, term, flag_get, _ = self._execute_chunk_emulator(chosen.actions)
        chosen.x_pos = real_x
        chosen.emu_state = self.env.dump_state()
        chosen.action_history = self.env.current_action_history()
        lat, gru = self._encode_observation()
        chosen.latent = lat
        chosen.gru_hidden = gru

        if flag_get or chosen.flag_get:
            self.done = True
            self.flag = True
            return

        if term or chosen.terminal:
            bt_lat, bt_gru = self._handle_backtrack()
            self._rebuild_tree(bt_lat, bt_gru)
            return

        if chosen.x_pos > old_x:
            self.commits_since_progress = 0
            if chosen.x_pos > self.last_cp_x + self.cfg.checkpoint_every_px:
                self.checkpoints.append(Checkpoint(
                    emu_state=chosen.emu_state.copy(),
                    latent=chosen.latent.copy(),
                    gru_hidden=chosen.gru_hidden.copy(),
                    action_history=chosen.action_history.copy(),
                    x_pos=chosen.x_pos,
                    committed_at=self.total_committed,
                    retries=0,
                ))
                self.last_cp_x = chosen.x_pos
        else:
            self.commits_since_progress += 1
            if self.commits_since_progress >= self.cfg.stall_threshold:
                bt_lat, bt_gru = self._handle_backtrack()
                self._rebuild_tree(bt_lat, bt_gru)

    # --- Search: dynamics-based expansion, no emulator ---

    def search_and_commit_once(self, buffer: ReplayBuffer, use_network: bool) -> None:
        for _ in range(self.cfg.iterations_per_commit):
            root = self.nodes[self.root]
            root_x = root.x_pos
            path = [self.root]
            current = self.root
            leaf_value = 0.0

            cur_latent = root.latent
            cur_gru = root.gru_hidden

            while True:
                node = self.nodes[current]
                assert node.latent is not None and node.gru_hidden is not None
                cur_latent = node.latent
                cur_gru = node.gru_hidden

                if node.expansions_left > 0:
                    policy_probs = None
                    if use_network and self.networks is not None:
                        policy_probs, _ = self._predict(cur_latent, cur_gru)
                        node.policy_prior = policy_probs
                    chunk = self._sample_chunk(policy_probs)

                    if use_network and self.networks is not None:
                        child_lat, child_gru, pred_reward, done_prob = \
                            self._dynamics_expand_chunk(cur_latent, chunk, cur_gru)
                        is_terminal = done_prob > 0.5
                    else:
                        self.env.load_state(root.emu_state)
                        self.env.load_action_history(root.action_history)
                        for pi in path[1:]:
                            pnode = self.nodes[pi]
                            for a in pnode.actions:
                                self.env.step_action(a)
                                self.total_env_steps += 1
                        _, x_pos, term, flag, _ = self._execute_chunk_emulator(chunk)
                        child_lat, child_gru = self._encode_observation()
                        pred_reward = 0.0
                        is_terminal = term
                        done_prob = 1.0 if term else 0.0

                    child_idx = self.allocate_node()
                    child = self.nodes[child_idx]
                    child.actions = chunk
                    child.parent = current
                    child.latent = child_lat
                    child.gru_hidden = child_gru
                    child.predicted_reward = pred_reward
                    child.terminal = is_terminal
                    child.expansions_left = 0 if is_terminal else self.cfg.max_children

                    if use_network and self.networks is not None:
                        _, child_value = self._predict(child_lat, child_gru)
                        child.x_pos = root_x + int(child_value * 200.0)
                        leaf_value = float(child_value) * 200.0
                        if is_terminal:
                            leaf_value = -100.0
                    else:
                        child.x_pos = x_pos
                        child.flag_get = flag
                        x_progress = float(x_pos - root_x)
                        if is_terminal:
                            leaf_value = (x_progress + 500.0) if flag else (x_progress - 100.0)
                        else:
                            leaf_value = x_progress + self._xpos_value_emu(x_pos)

                    node.children.append(child_idx)
                    node.expansions_left -= 1
                    path.append(child_idx)
                    break

                if node.children:
                    next_child = self._select_child_puct(current) if use_network else max(
                        node.children,
                        key=lambda ci: (
                            0.0 if self.nodes[ci].visits == 0 else self.nodes[ci].total_value / self.nodes[ci].visits
                        ) + self.cfg.exploration_constant * math.sqrt(
                            max(1.0, math.log(max(1.0, float(max(1, node.visits)))))
                            / max(1.0, float(max(1, self.nodes[ci].visits)))
                        ),
                    )
                    cnode = self.nodes[next_child]
                    path.append(next_child)
                    current = next_child
                    if cnode.terminal:
                        leaf_value = -100.0
                        break
                    continue

                leaf_value = -100.0
                break

            self._backprop(path, leaf_value)

            if self._tree_live_nodes() >= self.cfg.max_tree_nodes:
                break

        self._do_commit(buffer, use_network)

    def _xpos_value_emu(self, from_x: int) -> float:
        """Fallback: emulator-based random rollout for round 1 (no network)."""
        best_x = from_x
        for _ in range(self.cfg.rollout_depth):
            a = int(self.rng.choice(NUM_ACTIONS, p=DEFAULT_ROLLOUT_WEIGHTS / DEFAULT_ROLLOUT_WEIGHTS.sum()))
            _, term, flag, x = self.env.step_action(a)
            self.total_env_steps += 1
            if flag:
                best_x = max(best_x, x + 500)
                break
            best_x = max(best_x, x)
            if term:
                break
        return float(best_x - from_x)

    def run(self, buffer: ReplayBuffer, use_network: bool) -> RunStats:
        start = time.perf_counter()
        level = self.env.level
        self.initialize()

        while not self.done:
            elapsed = time.perf_counter() - start
            if self.total_committed >= self.cfg.max_committed or elapsed >= self.cfg.timeout:
                break
            self.search_and_commit_once(buffer, use_network=use_network)

        elapsed = time.perf_counter() - start
        stats = RunStats(
            level=level,
            flags=1 if self.flag else 0,
            best_x=self.best_x,
            committed=self.total_committed,
            env_steps=self.total_env_steps,
            generated_samples=self.samples_generated,
            elapsed_s=elapsed,
            dynamics_expansions=self.dynamics_expansions,
            emulator_expansions=self.emulator_expansions,
        )

        # Compute retroactive MC returns and finalize training samples
        self._finalize_samples(buffer, stats)

        return stats


def train_muzero(
    cfg: Config,
    networks: MuZeroNetworks,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    device: torch.device,
    tqdm_disable: bool = False,
    progress_cb: Callable[[int, int, float, float], None] | None = None,
) -> TrainStats:
    from tqdm import tqdm

    networks.train()
    stats = TrainStats()
    if len(buffer) < cfg.batch_size:
        return stats

    # Train/val split
    n = len(buffer)
    all_indices = np.arange(n)
    np.random.shuffle(all_indices)
    n_val = max(1, int(n * cfg.val_fraction))
    val_indices = all_indices[:n_val]
    train_indices = all_indices[n_val:]

    batches_per_epoch = max(1, len(train_indices) // cfg.batch_size)
    train_epochs = max(cfg.min_train_epochs, min(cfg.max_train_epochs, len(train_indices) // cfg.batch_size))
    best_val = float("inf")
    epochs_no_improve = 0

    epoch_bar = tqdm(
        range(train_epochs), desc="epochs", disable=tqdm_disable, leave=False,
    )
    for epoch in epoch_bar:
        # --- Training pass ---
        networks.train()
        total_pl, total_vl, total_dl, total_tl, n_b = 0.0, 0.0, 0.0, 0.0, 0
        batch_bar = tqdm(
            range(batches_per_epoch), desc=f"  ep{epoch}", disable=tqdm_disable, leave=False,
        )
        for _ in batch_bar:
            idx = np.random.choice(train_indices, size=cfg.batch_size, replace=True)
            batch = buffer.make_muzero_batch(idx, device, cfg.chunk_size)
            pl, vl, dl, tl = networks.compute_loss(batch)

            optimizer.zero_grad(set_to_none=True)
            tl.backward()
            nn.utils.clip_grad_norm_(networks.parameters(), 1.0)
            optimizer.step()

            total_pl += float(pl.item())
            total_vl += float(vl.item())
            total_dl += float(dl.item())
            total_tl += float(tl.item())
            n_b += 1

            batch_bar.set_postfix(loss=f"{float(tl.item()):.3f}")

            if progress_cb is not None and n_b % 10 == 0:
                progress_cb(epoch, n_b, float(tl.item()), float(pl.item()))

        if n_b > 0:
            stats.policy_loss = total_pl / n_b
            stats.value_loss = total_vl / n_b
            stats.total_loss = total_tl / n_b
            stats.batches += n_b
        stats.epochs += 1

        # --- Validation pass ---
        networks.eval()
        val_batches = max(1, n_val // cfg.batch_size)
        val_total = 0.0
        val_n = 0
        with torch.no_grad():
            for _ in range(val_batches):
                vi = np.random.choice(val_indices, size=min(cfg.batch_size, n_val), replace=True)
                vbatch = buffer.make_muzero_batch(vi, device, cfg.chunk_size)
                _, _, _, vl_t = networks.compute_loss(vbatch)
                val_total += float(vl_t.item())
                val_n += 1
        if val_n > 0:
            stats.val_loss = val_total / val_n

        epoch_bar.set_postfix(
            train=f"{stats.total_loss:.3f}",
            val=f"{stats.val_loss:.3f}",
            best=f"{min(best_val, stats.val_loss):.3f}",
        )

        # Early stopping
        if stats.val_loss < best_val:
            best_val = stats.val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if epochs_no_improve >= cfg.patience and epoch >= cfg.min_train_epochs:
            stats.stopped_early = True
            break

    return stats


def parse_levels(values: list[str]) -> list[tuple[int, int]]:
    levels: list[tuple[int, int]] = []
    for v in values:
        w_s = v.split(",")
        if len(w_s) != 2:
            raise ValueError(f"Invalid level '{v}', expected 'world,stage'")
        levels.append((int(w_s[0]), int(w_s[1])))
    return levels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expert Iteration prototype (MCTS + NN) for Mario FCEUMM.")
    parser.add_argument("--rom-path", type=str, default="tas_data/smb_original.nes")
    parser.add_argument("--levels", action="append", default=None)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--max-committed", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--chunk-size", type=int, default=10)
    parser.add_argument("--max-children", type=int, default=7)
    parser.add_argument("--iterations-per-commit", type=int, default=20)
    parser.add_argument("--rollout-depth", type=int, default=30)
    parser.add_argument("--checkpoint-every-px", type=int, default=40)
    parser.add_argument("--max-retries", type=int, default=100)
    parser.add_argument("--stall-threshold", type=int, default=5)
    parser.add_argument("--max-tree-nodes", type=int, default=2000)
    parser.add_argument("--min-train-epochs", type=int, default=2)
    parser.add_argument("--max-train-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--buffer-size", type=int, default=50000)
    parser.add_argument("--emu-every", type=int, default=2,
                        help="(legacy) Fixed modulo schedule; ignored when adaptive scheduling is active")
    parser.add_argument("--vs-tolerance", type=float, default=200.0,
                        help="V(s) error tolerance for 'close' classification")
    parser.add_argument("--min-emu-frac", type=float, default=0.2,
                        help="Minimum fraction of rounds that stay emulator (0.0-1.0)")
    parser.add_argument("--warmup-rounds", type=int, default=2,
                        help="Always use emulator for the first N rounds")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-model", type=str, default="checkpoints/muzero_mcts.pt")
    parser.add_argument("--tui", action="store_true",
                        help="Launch blessed TUI dashboard instead of text output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_levels = args.levels if args.levels else ["1,1", "1,2", "1,3", "1,4"]
    levels = parse_levels(raw_levels)
    cfg = Config(
        rom_path=args.rom_path,
        device=args.device,
        chunk_size=args.chunk_size,
        max_children=args.max_children,
        iterations_per_commit=args.iterations_per_commit,
        rollout_depth=args.rollout_depth,
        checkpoint_every_px=args.checkpoint_every_px,
        max_retries=args.max_retries,
        stall_threshold=args.stall_threshold,
        max_tree_nodes=args.max_tree_nodes,
        max_committed=args.max_committed,
        timeout=args.timeout,
        rounds=args.rounds,
        min_train_epochs=args.min_train_epochs,
        max_train_epochs=args.max_train_epochs,
        patience=args.patience,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        lr=args.lr,
        buffer_size=args.buffer_size,
        emu_every=args.emu_every,
        vs_tolerance=args.vs_tolerance,
        min_emu_frac=args.min_emu_frac,
        warmup_rounds=args.warmup_rounds,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    # MarioSingleEnv warms up on each reset; no prewarm needed
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable, falling back to CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(cfg.device)

    networks = MuZeroNetworks(
        in_channels=cfg.frame_stack * 3,
        latent_dim=LATENT_DIM,
        gru_dim=GRU_DIM,
        num_actions=NUM_ACTIONS,
        action_history_len=cfg.action_history_len,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(networks.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    buffer = ReplayBuffer(cfg.buffer_size)

    use_tui = getattr(args, "tui", False)
    dashboard = None
    if use_tui:
        try:
            from muzero_tui import Dashboard
            dashboard = Dashboard(levels, cfg.rounds)
        except ImportError:
            use_tui = False

    dash_ctx = dashboard if (use_tui and dashboard is not None) else nullcontext()
    if not use_tui:
        print("=== MuZero MCTS (Learned Dynamics) ===")
        print(f"Device: {device}")
        print(f"Levels: {[f'{w}-{s}' for w, s in levels]}")
        print(
            f"Params: chunk={cfg.chunk_size} max_children={cfg.max_children} "
            f"iter/commit={cfg.iterations_per_commit} max_committed={cfg.max_committed}"
        )
        print()

    scheduler = AdaptiveScheduler(
        tolerance=cfg.vs_tolerance,
        warmup_rounds=cfg.warmup_rounds,
        warmup_threshold=0.3,
        max_dyn_frac=1.0 - cfg.min_emu_frac,
        window_size=500,
    )
    sched_rng = np.random.default_rng(cfg.seed + 999)

    vs_history: list[dict] = []
    total_start = time.perf_counter()
    with dash_ctx:
        for round_idx in range(cfg.rounds):
            use_network = scheduler.should_use_dynamics(round_idx, sched_rng)
            round_start = time.perf_counter()
            round_stats: list[RunStats] = []
            round_flags = 0
            round_best_x = []
            round_samples = 0
            round_env_steps = 0

            mode_str = "dynamics" if use_network else "emulator"
            fc = scheduler.fraction_close
            dp = scheduler.dynamics_probability
            if not use_tui:
                print(
                    f"--- Round {round_idx + 1}/{cfg.rounds} ({mode_str}, "
                    f"dyn_prob={dp * 100:.0f}%, frac_close={fc * 100:.0f}%) ---"
                )
            for li, level in enumerate(levels):
                per_level_seed = cfg.seed + round_idx * 1000 + li * 17
                level_cfg = Config(
                    **{**cfg.__dict__, "seed": per_level_seed},
                )
                adapter = MarioEnvAdapter(level_cfg, level)
                mcts = MuZeroMCTS(level_cfg, adapter, networks if use_network else None, device)
                stats = mcts.run(buffer=buffer, use_network=use_network)
                adapter.close()

                round_stats.append(stats)
                round_flags += stats.flags
                round_best_x.append(stats.best_x)
                round_samples += stats.generated_samples
                round_env_steps += stats.env_steps
                if use_tui and dashboard is not None:
                    dashboard.update_level(
                        round_idx + 1, level, bool(stats.flags), stats.best_x, 0.0, stats.committed,
                        [], [], [], is_dynamics=use_network,
                    )
                if not use_tui:
                    print(
                        f"  level {level[0]}-{level[1]} | flag={stats.flags} best_x={stats.best_x:4d} "
                        f"committed={stats.committed:4d} env_steps={stats.env_steps:6d} "
                        f"samples={stats.generated_samples:4d} t={stats.elapsed_s:6.2f}s"
                    )

            # Feed V(s) data from emulator rounds into the adaptive scheduler
            if not use_network:
                for s in round_stats:
                    scheduler.record(s.value_predictions, s.value_actuals)

            train_stats = train_muzero(
                cfg, networks, optimizer, buffer, device,
                tqdm_disable=use_tui,
                progress_cb=None,
            )
            round_elapsed = time.perf_counter() - round_start
            avg_best_x = float(np.mean(round_best_x)) if round_best_x else 0.0
            env_s = round_env_steps / max(1e-6, round_elapsed)
            fc = scheduler.fraction_close
            dp = scheduler.dynamics_probability
            if use_tui and dashboard is not None:
                dashboard.update_training(
                    round_idx + 1,
                    "dynamics" if use_network else "emulator",
                    round_flags, avg_best_x, len(buffer), round_samples,
                    env_s, train_stats.policy_loss, train_stats.value_loss,
                    train_stats.total_loss, train_stats.val_loss,
                    train_stats.epochs, train_stats.batches, train_stats.stopped_early,
                    fraction_close=fc,
                    dynamics_prob=dp,
                )
            if not use_tui:
                print(
                    f"Round summary: flags={round_flags}/{len(levels)} avg_best_x={avg_best_x:.1f} "
                    f"buffer={len(buffer)} new_samples={round_samples} env_steps={round_env_steps} "
                    f"({env_s:.0f} env_steps/s) "
                    f"frac_close={fc * 100:.0f}% dyn_prob={dp * 100:.0f}%"
                )
                early_str = " (early stop)" if train_stats.stopped_early else ""
                print(
                    f"  train: policy_loss={train_stats.policy_loss:.4f} value_loss={train_stats.value_loss:.4f} "
                    f"total_loss={train_stats.total_loss:.4f} val_loss={train_stats.val_loss:.4f} "
                    f"epochs={train_stats.epochs} batches={train_stats.batches}{early_str}"
                )
            round_vs = [h for h in vs_history if h["round"] == round_idx + 1]
            if round_vs and not use_tui:
                print_vs_histogram(round_vs)
            if not use_tui:
                print()

    total_elapsed = time.perf_counter() - total_start
    print(f"Finished in {total_elapsed:.1f}s. Saving model to: {args.save_model}")
    torch.save(networks.state_dict(), args.save_model)


if __name__ == "__main__":
    main()
