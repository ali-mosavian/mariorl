"""DDQN Learner for Double DQN training.

Implements the Learner protocol for Double DQN:
- Computes TD loss using Double DQN targets
- Uses symlog transform for scale-invariant Q-learning
- Uses MSE loss for strong gradients on death transitions
- Supports N-step returns with correct gamma discounting
- Uses importance sampling weights for PER correction
- Includes entropy regularization for exploration
- Supports soft and hard target updates
- Returns training metrics for logging
"""

from typing import Any
from dataclasses import field
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from mario_rl.core.config import LEVEL_DISCOUNT
from mario_rl.models.ddqn import symexp
from mario_rl.models.ddqn import symlog
from mario_rl.models.protocols import DDQNModel
from mario_rl.mcts.protocols import ValueAdapter
from mario_rl.mcts.protocols import PolicyAdapter


@dataclass
class DDQNLearner:
    """Learner for Double DQN training.

    Computes Double DQN loss with N-step returns and symlog transform:
        target = symlog(r + γ^n * symexp(Q_target(s', a*)) * (1 - done))
        loss = mean(weights * mse_loss(Q_online(s, a), target))

    The network learns symlog-scaled Q-values. Combined with MSE loss:
    - Symlog compresses scale (prevents Q-value explosion)
    - MSE gives strong gradients for large errors (death transitions)
    - Gradient clipping (max_grad_norm=100) provides safety

    Features:
    - Symlog transform for scale-invariant Q-learning
    - MSE loss for strong death gradients (no Huber capping)
    - N-step returns with correct gamma^n discounting
    - Importance sampling weights for PER bias correction
    - Entropy regularization for exploration

    The model can be any DDQNModel implementation (CNN for frames, MLP for RAM).
    """

    model: DDQNModel
    gamma: float = LEVEL_DISCOUNT
    n_step: int = 1
    entropy_coef: float = 0.01

    # MCTS adapter (injected by factory, optional)
    mcts_adapter: PolicyAdapter | ValueAdapter | None = None

    # Pre-computed n-step gamma (computed in __post_init__)
    _n_step_gamma: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Pre-compute n-step gamma for efficiency."""
        self._n_step_gamma = self.gamma**self.n_step

    def compute_loss(
        self,
        states: Tensor,
        actions: Tensor,
        rewards: Tensor,
        next_states: Tensor,
        dones: Tensor,
        weights: Tensor | None = None,
        action_histories: Tensor | None = None,
        next_action_histories: Tensor | None = None,
        danger_targets: Tensor | None = None,
        danger_loss_coef: float = 0.1,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Compute Double DQN loss for a batch of transitions.

        Uses symlog Q-values with MSE loss:
        1. Get Q_target in symlog space from target network
        2. Convert to real space: Q_real = symexp(Q_target)
        3. Compute Bellman target: target_real = r + γ * Q_real * (1-done)
        4. Convert back to symlog: target = symlog(target_real)
        5. Loss = MSE(Q_online, target) - both in symlog space

        Args:
            states: Current observations (batch, *obs_shape)
            actions: Actions taken (batch,)
            rewards: Rewards received (batch,) - N-step cumulative rewards
            next_states: Next observations (batch, *obs_shape) - state after N steps
            dones: Episode termination flags (batch,)
            weights: Importance sampling weights for PER (batch,), None for uniform
            action_histories: Optional action history for current states (batch, history_len, num_actions)
            next_action_histories: Optional action history for next states
            danger_targets: Optional danger targets for auxiliary prediction (batch, num_bins)
            danger_loss_coef: Coefficient for danger prediction loss (default 0.1)

        Returns:
            loss: Scalar loss tensor for backpropagation
            metrics: Dict with training metrics
        """
        # Determine if we need danger predictions
        has_danger_aux = (
            danger_targets is not None
            and hasattr(self.model, "danger_prediction_bins")
            and self.model.danger_prediction_bins > 0
        )

        # Current Q-values for taken actions (in symlog space)
        action_hist = (
            action_histories
            if action_histories is not None
            and hasattr(self.model, "action_history_len")
            and self.model.action_history_len > 0
            else None
        )

        if has_danger_aux:
            current_q, danger_pred = self.model(
                states,
                network="online",
                action_history=action_hist,
                return_danger=True,
            )
        else:
            current_q = self.model(
                states,
                network="online",
                action_history=action_hist,
            )
            danger_pred = None

        current_q_selected = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)  # (batch,)

        # Double DQN target:
        # 1. Select best action using online network (argmax works since symlog is monotonic)
        # 2. Evaluate that action using target network
        # 3. Convert to real space, apply Bellman, convert back to symlog
        with torch.no_grad():
            # Determine auxiliary inputs for next states
            next_hist = (
                next_action_histories
                if next_action_histories is not None
                and hasattr(self.model, "action_history_len")
                and self.model.action_history_len > 0
                else None
            )

            # Action selection with online network (symlog-scaled, but argmax is invariant)
            next_q_online = self.model(next_states, network="online", action_history=next_hist)
            next_q_target = self.model(next_states, network="target", action_history=next_hist)

            best_actions = next_q_online.argmax(dim=1)  # type: ignore[union-attr]  # (batch,)

            # Value evaluation with target network (symlog-scaled)
            next_q_selected_symlog = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)  # type: ignore[union-attr]

            # Convert to real space for Bellman update
            next_q_selected_real = symexp(next_q_selected_symlog)

            # TD target in real space: r + γ^n * Q_target(s', a*) * (1 - done)
            target_q_real = rewards + self._n_step_gamma * next_q_selected_real * (1.0 - dones.float())

            # Convert target back to symlog space
            target_q = symlog(target_q_real)

        # Compute element-wise MSE loss (both in symlog space)
        # MSE instead of Huber: gives strong gradients for large TD errors (death)
        # Symlog compresses scale, grad clipping (max_grad_norm=100) prevents explosion
        element_wise_loss = F.mse_loss(current_q_selected, target_q, reduction="none")

        # Apply importance sampling weights for PER bias correction
        if weights is not None:
            td_loss = (weights * element_wise_loss).mean()
        else:
            td_loss = element_wise_loss.mean()

        # Entropy regularization: encourage exploration by penalizing low entropy
        # Q-values are in symlog space, softmax still gives valid distribution
        policy = F.softmax(current_q, dim=1)
        log_policy = F.log_softmax(current_q, dim=1)
        entropy = -(policy * log_policy).sum(dim=1).mean()

        # Auxiliary danger prediction loss
        danger_loss = torch.tensor(0.0, device=states.device)
        if has_danger_aux and danger_pred is not None and danger_targets is not None:
            # Binary cross-entropy for danger prediction
            danger_loss = F.binary_cross_entropy(danger_pred, danger_targets)

        # Total loss: TD loss + danger loss - entropy bonus (we want to maximize entropy)
        loss = td_loss + danger_loss_coef * danger_loss - self.entropy_coef * entropy

        # Compute TD errors for prioritized replay (in symlog space)
        td_errors = (current_q_selected - target_q).abs().detach()

        # Training metrics (convert to real space for interpretability)
        current_q_real = symexp(current_q_selected).detach()
        metrics: dict[str, Any] = {
            "loss": loss.item(),
            "td_loss": td_loss.item(),
            "danger_loss": danger_loss.item() if has_danger_aux else 0.0,
            "q_mean": current_q_real.mean().item(),
            "q_max": current_q_real.max().item(),
            "td_error": td_errors.mean().item(),
            "td_errors": td_errors,
            "target_q_mean": target_q_real.mean().item(),
            "entropy": entropy.item(),
        }

        return loss, metrics

    def update_targets(self, tau: float = 0.005) -> None:
        """Update target network weights.

        Args:
            tau: Interpolation coefficient.
                 tau=1.0 means hard copy (sync).
                 tau<1.0 means soft update (polyak averaging).
        """
        if tau >= 1.0:
            self.model.sync_target()
        else:
            self.model.soft_update(tau)
