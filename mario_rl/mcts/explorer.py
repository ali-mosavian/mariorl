"""
MCTS Explorer for training data collection.

Collects ALL transitions from ALL branches (good and bad paths)
for complete value landscape learning.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from mario_rl.core.types import Transition
from mario_rl.mcts.branch import for_search
from mario_rl.mcts.config import MCTSConfig
from mario_rl.mcts.node import MCTSNode
from mario_rl.mcts.protocols import PolicyAdapter, ValueAdapter, WorldModelAdapter


def _hash_obs(obs: np.ndarray) -> str:
    """Count unique observations for diagnostics."""
    return hashlib.md5(obs.tobytes()).hexdigest()


@dataclass
class ExplorationResult:
    """
    Result from MCTS exploration.

    Attributes:
        transitions: All transitions collected from all branches
        trajectories: Separate simulation paths for n-step replay
        best_action: Best action from root based on visit counts
        best_sequence: Best action sequence found during rollouts (like old MCTS)
        best_sequence_reward: Total reward of best sequence
        root: Root node of the search tree (for analysis)
        stats: Exploration statistics
    """

    transitions: list[Transition]
    best_action: int
    best_sequence: list[int]  # Action sequence from best rollout
    best_sequence_reward: float  # Reward of best sequence
    root: MCTSNode
    stats: dict[str, Any]
    trajectories: list[list[Transition]]


@dataclass
class MCTSExplorer:
    """
    MCTS explorer that collects ALL transitions for training.

    Works with any RL algorithm through protocol-based adapters.
    Collects both successful and failed trajectories to learn
    complete value landscape.

    Two modes:
    1. Real MCTS: Uses environment save/restore (for training)
    2. Imagined MCTS: Uses world model (for inference without emulator)

    Attributes:
        config: MCTS configuration
        policy: Policy adapter for action selection
        value_fn: Value adapter for leaf evaluation
        num_actions: Number of available actions
        world_model: Optional world model for imagined rollouts
    """

    config: MCTSConfig
    policy: PolicyAdapter
    value_fn: ValueAdapter
    num_actions: int
    world_model: Optional[WorldModelAdapter] = None

    # Equal observations can hide different velocities or timers. Count them only for diagnostics.
    _visited_states: set[str] = field(init=False, default_factory=set)

    # Statistics (mutable)
    _total_simulations: int = field(init=False, default=0)
    _total_transitions: int = field(init=False, default=0)
    _total_explorations: int = field(init=False, default=0)

    def explore(
        self,
        env: Any,  # gym.Env with unwrapped.dump_state/load_state
        root_obs: np.ndarray,
        get_obs_fn: Optional[Callable[[Any], np.ndarray]] = None,
    ) -> ExplorationResult:
        """
        Run MCTS from current state, collect ALL transitions.

        This is the main entry point for training data collection.
        Uses real environment with save/restore.

        Args:
            env: Environment with save/restore capability
                Must have env.unwrapped.dump_state() and load_state()
            root_obs: Current observation (C, H, W)
            get_obs_fn: Optional function to get observation from env
                If None, uses env.unwrapped.screen

        Returns:
            ExplorationResult containing all transitions and best action
        """
        trajectories: list[list[Transition]] = []

        # Track best rollout sequence (like old MCTS)
        best_sequence: list[int] = []
        best_sequence_reward: float = float("-inf")

        # Clear visited states from previous MCTS call
        # Each MCTS search is independent - old states are irrelevant
        self._visited_states.clear()

        # Save root state
        env = for_search(env)
        root_snapshot = env.unwrapped.dump_state()

        # Create root node and mark as visited
        root = MCTSNode(
            state=root_snapshot,
            obs=root_obs.copy(),
        )
        self._visited_states.add(_hash_obs(root_obs))

        # Track metrics for this search
        rollouts_done = 0
        expansions_done = 0

        try:
            for _ in range(self.config.num_simulations):
                env.unwrapped.load_state(root_snapshot)
                node, path = self._select(root, env, get_obs_fn)
                ready = node is root or node.visits >= self.config.min_visits_for_expansion
                if ready and not node.terminal and not node.is_fully_expanded(self.num_actions):
                    node, edge = self._expand(node, env, get_obs_fn)
                    path.append(edge)
                    expansions_done += 1

                if node.terminal:
                    continuation = 0.0
                else:
                    continuation, rollout = self._rollout(node, env, get_obs_fn)
                    path.extend(rollout)
                    rollouts_done += bool(rollout)

                trajectories.append(path)
                value = self._backpropagate(node, continuation)
                if value > best_sequence_reward:
                    best_sequence_reward = value
                    best_sequence = [transition.action for transition in path]
                self._total_simulations += 1
        finally:
            env.unwrapped.load_state(root_snapshot)

        best_action = self._get_best_action(root)
        best_sequence = best_sequence[: self.config.sequence_length] or [best_action]

        all_transitions = [step for path in trajectories for step in path]
        self._total_transitions += len(all_transitions)
        self._total_explorations += 1

        # Compute visit distribution at root
        visit_counts = {child.action: child.visits for child in root.children}
        best_action_visits = visit_counts.get(best_action, 0)
        total_child_visits = sum(visit_counts.values())

        # Root value estimate
        root_value = root.value if root.visits > 0 else 0.0

        return ExplorationResult(
            transitions=all_transitions,
            trajectories=trajectories,
            best_action=best_action,
            best_sequence=best_sequence,
            best_sequence_reward=best_sequence_reward,
            root=root,
            stats={
                "simulations": self.config.num_simulations,
                "transitions_collected": len(all_transitions),
                "tree_depth": self._get_tree_depth(root),
                "tree_size": self._count_nodes(root),
                "best_sequence_length": len(best_sequence),
                "best_sequence_reward": best_sequence_reward,
                # New metrics
                "rollouts_done": rollouts_done,
                "expansions": expansions_done,
                "unique_states": len(self._visited_states),
                "best_action_visits": best_action_visits,
                "total_child_visits": total_child_visits,
                "root_value": root_value,
                "visit_distribution": visit_counts,
            },
        )

    def explore_imagined(
        self,
        obs: np.ndarray,
    ) -> int:
        """
        Run imagined MCTS using world model (no environment needed).

        This is for inference when we don't have access to the emulator.
        Uses learned world model to predict transitions.

        Args:
            obs: Current observation

        Returns:
            Best action to take
        """
        if self.world_model is None:
            raise ValueError("World model required for imagined MCTS")

        # Encode observation to latent space
        latent = self.world_model.encode(obs)

        # Create root node (no snapshot needed for imagined MCTS)
        root = MCTSNode(
            state=np.array([]),  # Not used
            obs=obs.copy(),
        )
        root_latent = latent

        for _ in range(self.config.num_simulations):
            # Selection in latent space
            node = root
            current_latent = root_latent.clone()

            while not node.terminal and node.is_fully_expanded(self.num_actions):
                node = node.best_child(
                    self.config.exploration_constant,
                    use_puct=self.config.use_prior,
                    prior_weight=self.config.prior_weight,
                )
                # Imagine step to update latent
                assert node.action is not None, "Child node must have an action"
                current_latent, _, done = self.world_model.imagine_step(current_latent, node.action)
                if done:
                    node.terminal = True
                    break

            if node.terminal:
                self._backpropagate(node, 0.0)
            else:
                # Expansion
                untried = node.get_untried_actions(self.num_actions)
                if untried:
                    action = self._select_expansion_action(node, untried)
                    next_latent, reward, done = self.world_model.imagine_step(current_latent, action)

                    # Decode for observation (optional, for node storage)
                    try:
                        next_obs = self.world_model.decode(next_latent)
                    except NotImplementedError:
                        next_obs = obs  # Fallback

                    child = MCTSNode(
                        state=np.array([]),
                        obs=next_obs,
                        parent=node,
                        action=action,
                        terminal=done,
                        reward=float(reward),
                    )
                    if self.config.use_prior:
                        child.prior = float(self.policy.get_action_probs(node.obs)[action])
                    node.children.append(child)
                    value = 0.0 if done else self.value_fn.get_value(next_obs)
                    self._backpropagate(child, value)

        return self._get_best_action(root)

    @staticmethod
    def _step(env: Any, obs: np.ndarray, action: int, get_obs_fn: Optional[Callable]) -> Transition:
        next_obs, reward, done, truncated, info = env.step(action)
        if get_obs_fn is not None:
            next_obs = get_obs_fn(env)
        return Transition(
            state=obs,
            action=action,
            reward=float(reward),
            next_state=np.array(next_obs, copy=True),
            done=bool(done or truncated or info.get("actual_death")),
            flag_get=bool(info.get("flag_get")),
            action_history=info.get("previous_action_history"),
            next_action_history=info.get("action_history"),
        )

    def _select(
        self,
        node: MCTSNode,
        env: Any,
        get_obs_fn: Optional[Callable[[Any], np.ndarray]],
    ) -> tuple[MCTSNode, list[Transition]]:
        """
        Select leaf node using UCB/PUCT, collecting transitions.

        Traverses tree from root to a leaf node that needs expansion,
        replaying actions in the environment along the way.
        """
        transitions: list[Transition] = []

        while not node.terminal and node.is_fully_expanded(self.num_actions):
            # Select best child
            best_child = node.best_child(
                self.config.exploration_constant,
                use_puct=self.config.use_prior,
                prior_weight=self.config.prior_weight,
            )

            # Replay action in environment
            assert best_child.action is not None, "Child node must have an action"
            env.unwrapped.load_state(node.state)
            edge = self._step(env, node.obs, best_child.action, get_obs_fn)
            transitions.append(edge)
            node = best_child
            node.reward = edge.reward
            if edge.done:
                node.terminal = True
                break
            if node.visits < self.config.min_visits_for_expansion:
                break

        return node, transitions

    def _expand(
        self,
        node: MCTSNode,
        env: Any,
        get_obs_fn: Optional[Callable[[Any], np.ndarray]],
    ) -> tuple[MCTSNode, Transition]:
        untried = node.get_untried_actions(self.num_actions)
        # Select action for expansion
        action = self._select_expansion_action(node, untried)

        # Take action in environment
        env.unwrapped.load_state(node.state)
        transition = self._step(env, node.obs, action, get_obs_fn)
        self._visited_states.add(_hash_obs(transition.next_state))
        child = MCTSNode(
            state=env.unwrapped.dump_state(),
            obs=transition.next_state,
            parent=node,
            action=action,
            terminal=transition.done,
            reward=transition.reward,
        )

        # Set prior if using PUCT
        if self.config.use_prior:
            probs = self.policy.get_action_probs(node.obs)
            child.prior = probs[action]

        node.children.append(child)

        return child, transition

    def _select_expansion_action(
        self,
        node: MCTSNode,
        untried: list[int],
    ) -> int:
        """Select which untried action to expand."""
        if self.config.rollout_policy == "random":
            return int(np.random.choice(untried))

        if self.config.rollout_policy in ("policy", "mixed"):
            # Use policy to guide expansion
            probs = self.policy.get_action_probs(node.obs)
            # Mask tried actions
            mask = np.zeros_like(probs)
            mask[untried] = probs[untried]
            if mask.sum() > 0:
                mask = mask / mask.sum()
                return int(np.random.choice(len(mask), p=mask))

        return int(np.random.choice(untried))

    def _rollout(
        self,
        node: MCTSNode,
        env: Any,
        get_obs_fn: Optional[Callable[[Any], np.ndarray]],
    ) -> tuple[float, list[Transition]]:
        if self.config.value_source == "network":
            return self.value_fn.get_value(node.obs), []
        transitions: list[Transition] = []
        total_reward = 0.0
        discount = 1.0
        current_obs = node.obs
        env.unwrapped.load_state(node.state)
        for _ in range(self.config.max_rollout_depth):
            action = self._select_rollout_action(current_obs)
            edge = self._step(env, current_obs, action, get_obs_fn)
            transitions.append(edge)
            total_reward += discount * edge.reward
            if edge.done:
                return total_reward, transitions
            discount *= self.config.discount
            current_obs = edge.next_state
        if self.config.value_source == "mixed":
            total_reward += discount * self.value_fn.get_value(current_obs)
        return total_reward, transitions

    def _select_rollout_action(self, obs: np.ndarray) -> int:
        """Select action during rollout based on config."""
        if self.config.rollout_policy == "random":
            return int(np.random.randint(self.num_actions))

        if self.config.rollout_policy == "policy":
            return self.policy.get_action(obs)

        # Mixed policy
        if np.random.random() < self.config.policy_mix_ratio:
            return self.policy.get_action(obs)
        return int(np.random.randint(self.num_actions))

    def _backpropagate(self, node: MCTSNode, value: float) -> float:
        # Child scores compare actions at the parent, including the incoming edge.
        current: Optional[MCTSNode] = node
        while current is not None:
            if current.parent is not None:
                value = current.reward + self.config.discount * value
            current.visits += 1
            current.total_value += value
            current = current.parent
        return value

    def _get_best_action(self, root: MCTSNode) -> int:
        """Get best action from root based on visit counts."""
        if not root.children:
            # No children - use policy
            return self.policy.get_action(root.obs)

        best_child = max(root.children, key=lambda child: (child.visits, child.value))
        assert best_child.action is not None, "Best child must have an action"
        return best_child.action

    def _get_tree_depth(self, node: MCTSNode) -> int:
        """Get maximum depth of tree."""
        if not node.children:
            return 0
        return 1 + max(self._get_tree_depth(c) for c in node.children)

    def _count_nodes(self, node: MCTSNode) -> int:
        """Count total nodes in tree."""
        return 1 + sum(self._count_nodes(c) for c in node.children)

    def get_stats(self) -> dict[str, Any]:
        """Get exploration statistics."""
        return {
            "total_simulations": self._total_simulations,
            "total_transitions": self._total_transitions,
            "total_explorations": self._total_explorations,
            "avg_transitions_per_explore": (self._total_transitions / max(1, self._total_explorations)),
        }

    def reset_stats(self) -> None:
        """Reset exploration statistics."""
        self._total_simulations = 0
        self._total_transitions = 0
        self._total_explorations = 0

    def clear_visited_states(self) -> None:
        """Clear visited states cache (for starting fresh exploration)."""
        self._visited_states.clear()

    def reset(self) -> None:
        """Full reset: clear stats and visited states."""
        self.reset_stats()
        self.clear_visited_states()
