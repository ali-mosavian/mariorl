"""An emulator branch must not change the live frame stack, controls or reward."""

from contextlib import closing

import numpy as np
import pytest

from mario_rl.environment.snapshot_wrapper import create_snapshot_mario_env
from mario_rl.mcts import MCTSConfig, MCTSExplorer


class RunRight:
    def get_action(self, obs: np.ndarray) -> int:
        return 3

    def get_action_probs(self, obs: np.ndarray) -> np.ndarray:
        return np.eye(7)[3]

    def get_value(self, obs: np.ndarray) -> float:
        raise AssertionError("Unexpected value bootstrap")


@pytest.mark.parametrize("kind", ["frames", "ram"])
def test_simulated_inputs_and_deaths_leaked_into_the_next_real_step(kind: str) -> None:
    policy = RunRight()
    config = MCTSConfig(num_simulations=2, max_rollout_depth=45, rollout_policy="policy", value_source="rollout")
    explorer = MCTSExplorer(config, policy, policy, 7)
    with closing(create_snapshot_mario_env((1, 1), input_type=kind, checkpoint_interval=1)) as env:
        env.reset()
        obs, *_, info = env.step(4)
        control, expected_reward, _, _, expected = env.step(3)
        env.reset()
        obs, *_, info = env.step(4)
        screen = env.unwrapped.screen.copy()
        buttons = [pad.copy() for pad in env.unwrapped._controller_buffers]
        before = env.total_saves, env.total_restores
        result = explorer.explore(env, obs)
        assert before == (env.total_saves, env.total_restores)
        np.testing.assert_array_equal(env.unwrapped.screen, screen)
        for actual_pad, expected_pad in zip(env.unwrapped._controller_buffers, buttons, strict=True):
            np.testing.assert_array_equal(actual_pad, expected_pad)
        actual, reward, _, _, after = env.step(3)
        assert reward == pytest.approx(expected_reward)
        np.testing.assert_array_equal(actual, control)
        np.testing.assert_array_equal(after["action_history"], expected["action_history"])
        transition = result.transitions[0]
        np.testing.assert_array_equal(transition.state, obs)
        np.testing.assert_array_equal(transition.next_state, control)
        np.testing.assert_array_equal(transition.action_history, info["action_history"])
        np.testing.assert_array_equal(transition.next_action_history, expected["action_history"])
        assert transition.reward == pytest.approx(expected_reward)


@pytest.mark.parametrize("history", [0, 4])
def test_each_mcts_collection_reset_the_level_and_discarded_the_real_button_history(history: int) -> None:
    from types import SimpleNamespace

    from mario_rl.distributed.training_worker import TrainingWorker

    with closing(create_snapshot_mario_env((1, 1), input_type="ram", enabled=False, action_history_len=history)) as env:
        env.reset()
        env.step(3)
        second, _, _, _, info = env.step(3)
        learner = SimpleNamespace(model=SimpleNamespace(num_actions=7))
        worker = TrainingWorker(
            env=env, learner=learner, buffer_capacity=32, action_history_len=history, danger_prediction_bins=0
        )
        config = MCTSConfig(num_simulations=1, max_rollout_depth=1, rollout_policy="policy", value_source="rollout")
        worker._mcts_explorer = MCTSExplorer(config, RunRight(), RunRight(), 7)
        for _ in range(2):
            assert worker.collect_with_mcts(1)["mcts_actions_executed"] == 1
        np.testing.assert_array_equal(env.unwrapped.ram, second)
        if history:
            real = worker._current_episode.history[-1]
            np.testing.assert_array_equal(real.next_action_history, info["action_history"])
            np.testing.assert_array_equal(real.action_history[-1], np.eye(7)[3])


def test_ram_workers_ignored_enabled_mcts_without_a_frame_model_adapter() -> None:
    from types import SimpleNamespace

    from mario_rl.distributed.training_worker import TrainingWorker

    with closing(create_snapshot_mario_env((1, 1), input_type="ram", enabled=False)) as env:
        learner = SimpleNamespace(model=SimpleNamespace(num_actions=7), mcts_adapter=None)
        worker = TrainingWorker(
            env=env,
            learner=learner,
            buffer_capacity=32,
            mcts_enabled=True,
            mcts_periodic_interval=1,
            mcts_num_simulations=2,
            mcts_max_depth=2,
        )
        assert worker.should_use_mcts()
        assert worker.collect_with_mcts(1)["mcts_runs"] == 1


@pytest.mark.parametrize("history", [0, 4])
def test_stationary_policy_never_triggered_search_because_only_search_counted_stalls(
    history: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from mario_rl.distributed.training_worker import TrainingWorker

    monkeypatch.setattr(TrainingWorker, "_get_action", lambda self, state: 0)
    with closing(create_snapshot_mario_env((1, 1), input_type="ram", action_history_len=history, enabled=False)) as env:
        learner = SimpleNamespace(model=SimpleNamespace(num_actions=7), mcts_adapter=RunRight())
        worker = TrainingWorker(
            env=env,
            learner=learner,
            buffer_capacity=32,
            mcts_enabled=True,
            mcts_periodic_interval=100,
            mcts_stuck_threshold=3,
            mcts_num_simulations=2,
            mcts_max_depth=2,
            action_history_len=history,
            danger_prediction_bins=0,
        )
        assert not worker.should_use_mcts()
        worker.collect(5)
        assert worker.should_use_mcts()
        assert worker.collect_with_mcts(1)["mcts_runs"] == 1
        assert not worker.should_use_mcts()


def test_ddqn_bootstrapped_one_step_rollouts_as_if_they_spanned_three_steps() -> None:
    from types import SimpleNamespace
    from mario_rl.distributed.training_worker import TrainingWorker

    with closing(create_snapshot_mario_env((1, 1), input_type="ram", enabled=False)) as env:
        env.reset()
        direct = [env.step(3) for _ in range(3)]
        learner = SimpleNamespace(model=SimpleNamespace(num_actions=7))
        worker = TrainingWorker(env=env, learner=learner, buffer_capacity=32, n_step=3, gamma=0.5)
        config = MCTSConfig(num_simulations=2, max_rollout_depth=2, rollout_policy="policy", value_source="rollout")
        worker._mcts_explorer = MCTSExplorer(config, RunRight(), RunRight(), 7)
        worker.collect_with_mcts(1)
        # Each three-step branch gives exactly one complete target. The real path has taken one step.
        assert len(worker._buffer) == 2
        replay = worker._buffer._main
        assert replay._rewards[0] == pytest.approx(sum(0.5**i * step[1] for i, step in enumerate(direct)))
        np.testing.assert_array_equal(replay._next_states[0], direct[-1][0])
        np.testing.assert_array_equal(replay._next_action_histories[0], direct[-1][-1]["action_history"])
        np.testing.assert_array_equal(replay._states[0], replay._states[1])
