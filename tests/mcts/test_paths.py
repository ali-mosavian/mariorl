"""Regression checks for emulator MCTS path selection and returns."""

import numpy as np
import pytest

from mario_rl.mcts import MCTSConfig, MCTSExplorer


class Branches:
    def __init__(self, depth: int, same_observation: bool = False) -> None:
        self.unwrapped = self
        self.path = ()
        self.depth = depth
        self.same_observation = same_observation

    def dump_state(self) -> tuple[int, ...]:
        return self.path

    def load_state(self, state: tuple[int, ...]) -> None:
        self.path = state

    def step(self, action: int) -> tuple:
        assert len(self.path) < self.depth
        self.path += (action,)
        done = len(self.path) == self.depth
        win = done and all(a == 1 for a in self.path)
        obs = np.array([0] if self.same_observation else (0, *self.path), dtype=np.uint8)
        return obs, 10.0 if win else -1.0 if done else float(action), done, False, {"flag_get": win}

    def get_action_probs(self, obs: np.ndarray) -> np.ndarray:
        return np.array([0.0, 1.0])

    def get_action(self, obs: np.ndarray) -> int:
        return 1

    def get_value(self, obs: np.ndarray) -> float:
        raise AssertionError("Rollout-only MCTS should not query a value network")


def play(env: Branches, simulations: int, sequence: int = 4) -> object:
    cfg = MCTSConfig(
        num_simulations=simulations,
        max_rollout_depth=1,
        discount=0.5,
        rollout_policy="policy",
        value_source="rollout",
        use_prior=True,
        sequence_length=sequence,
    )
    result = MCTSExplorer(cfg, env, env, 2).explore(env, np.array([0], dtype=np.uint8))
    assert env.path == ()
    return result


def test_descent_before_expansion_left_only_one_root_choice() -> None:
    result = play(Branches(3), 9)
    assert {child.action for child in result.root.children} == {0, 1}
    assert result.root.visits == result.stats["total_child_visits"] == 9
    assert result.stats["tree_depth"] >= 2


def test_repeated_terminal_choice_lost_the_flag_reward_and_simulation_count() -> None:
    result = play(Branches(1), 8)
    children = {child.action: child for child in result.root.children}
    assert result.root.visits == 8
    assert children[1].value == 10.0 and children[0].value == -1.0
    assert result.best_action == 1
    assert result.best_sequence_reward == 10.0
    assert sum(t.flag_get for t in result.transitions) == children[1].visits


def test_identical_images_hid_distinct_states_and_a_winning_action() -> None:
    result = play(Branches(1, same_observation=True), 4)
    assert result.stats["tree_size"] == 3
    assert result.best_sequence == [1] and result.best_sequence_reward == 10.0


def test_winning_suffix_omitted_its_prefix_and_ignored_edge_rewards() -> None:
    result = play(Branches(3), 6)
    assert result.best_sequence == [1, 1, 1]
    assert result.best_sequence_reward == pytest.approx(1 + 0.5 + 0.25 * 10)
    assert play(Branches(3), 6, sequence=1).best_sequence == [1]


def test_an_expansion_earned_its_own_reward_and_discounted_the_rollout_once() -> None:
    result = play(Branches(2), 1)
    assert result.root.value == result.root.children[0].value == pytest.approx(1 + 0.5 * 10)
    assert result.transitions[-1].flag_get


def test_minimum_visits_previously_grew_a_grandchild_on_the_second_visit() -> None:
    env = Branches(5)
    cfg = MCTSConfig(
        num_simulations=3,
        max_rollout_depth=1,
        min_visits_for_expansion=3,
        rollout_policy="policy",
        value_source="rollout",
        use_prior=True,
    )
    result = MCTSExplorer(cfg, env, env, 2).explore(env, np.zeros(1, dtype=np.uint8))
    assert result.root.visits == 3
    assert result.stats["tree_depth"] == 1


def test_network_leaf_was_evaluated_after_an_unrequested_rollout() -> None:
    class Leaf(Branches):
        def get_value(self, obs: np.ndarray) -> float:
            return 8.0

    env = Leaf(3)
    cfg = MCTSConfig(num_simulations=1, discount=0.5, rollout_policy="policy", value_source="network")
    result = MCTSExplorer(cfg, env, env, 2).explore(env, np.zeros(1, dtype=np.uint8))
    assert result.root.value == 1 + 0.5 * 8
    assert len(result.transitions) == 1


def test_rollout_failure_does_not_move_the_live_player() -> None:
    class Broken(Branches):
        def get_action(self, obs: np.ndarray) -> int:
            raise RuntimeError("rollout failed")

    env = Broken(5)
    with pytest.raises(RuntimeError, match="rollout failed"):
        play(env, 1)
    assert env.path == ()


def test_restored_death_cannot_continue_into_another_life_and_collect_a_flag() -> None:
    class Restore(Branches):
        def step(self, action: int) -> tuple:
            if not self.path:
                self.path += (action,)
                return np.array([3]), -1.0, False, False, {"actual_death": True}
            return super().step(action)

    result = play(Restore(2), 1)
    assert result.best_sequence_reward == -1
    assert result.transitions[0].done
    assert len(result.transitions) == 1


def test_reused_observation_buffer_overwrote_states_from_previous_moves() -> None:
    class Shared(Branches):
        data = np.zeros(1, dtype=np.uint8)

        def step(self, action: int) -> tuple:
            _, reward, done, truncated, info = super().step(action)
            self.data[0] = len(self.path)
            return self.data, reward, done, truncated, info

    result = play(Shared(3), 1)
    assert [int(t.next_state[0]) for t in result.transitions] == [1, 2]


def test_imagined_terminal_children_lost_their_reward_on_repeat_visits() -> None:
    import torch

    class Model(Branches):
        def encode(self, obs: np.ndarray) -> torch.Tensor:
            return torch.zeros(1)

        def imagine_step(self, state: torch.Tensor, action: int) -> tuple:
            return state, 10.0 if action == 0 else -1.0, True

        def decode(self, state: torch.Tensor) -> np.ndarray:
            return np.array([0])

    env = Model(1)
    cfg = MCTSConfig(num_simulations=12, rollout_policy="policy", use_prior=True)
    explorer = MCTSExplorer(cfg, env, env, 2, world_model=env)
    assert explorer.explore_imagined(np.zeros(1, dtype=np.uint8)) == 0


def test_a_visit_tie_sent_mario_to_his_death_after_finding_the_flag() -> None:
    class FirstLoss(Branches):
        def get_action_probs(self, obs: np.ndarray) -> np.ndarray:
            return np.array([1.0, 0.0])

    result = play(FirstLoss(1), 2)
    assert result.best_action == 1
    assert result.best_sequence == [1]
