"""Check the priorities and death locations actually recorded by a RAM worker."""

from contextlib import closing

import pytest
import torch

from mario_rl.distributed.training_worker import TrainingWorker
from mario_rl.environment.snapshot_wrapper import create_snapshot_mario_env
from mario_rl.learners.ddqn import DDQNLearner
from mario_rl.models.ddqn import symexp
from mario_rl.models.ddqn import symlog
from mario_rl.models.ram_dqn import RAMDoubleDQN


def test_priorities_mixed_raw_rewards_and_symlog_q_values_without_previous_buttons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with closing(create_snapshot_mario_env((1, 1), input_type="ram", enabled=False)) as env:
        net = RAMDoubleDQN(feature_dim=32, hidden_dim=16, dropout=0, action_history_len=4)
        worker = TrainingWorker(
            env, DDQNLearner(net, gamma=0.997), buffer_capacity=128, batch_size=16, alpha=0.6, danger_prediction_bins=0
        )
        monkeypatch.setattr(worker, "_get_action", lambda obs: 3)
        worker.collect(40)
        batch = worker._buffer.sample(16)
        monkeypatch.setattr(worker._buffer, "sample", lambda *args, **kwargs: batch)
        with torch.no_grad():
            current = net.online(batch.states, batch.action_histories).gather(1, batch.actions[:, None]).squeeze(1)
            best = net.online(batch.next_states, batch.next_action_histories).argmax(1)
            future = net.target(batch.next_states, batch.next_action_histories).gather(1, best[:, None]).squeeze(1)
            target = symlog(batch.rewards + 0.997 * (1 - batch.dones) * symexp(future))
        errors = []
        monkeypatch.setattr(worker._buffer, "update_priorities", lambda indices, td: errors.extend(td))
        _, metrics = worker.train_step()
        torch.testing.assert_close(torch.as_tensor(errors), (current - target).abs())
        assert "td_errors" not in metrics


def test_a_restored_death_went_missing_from_the_hazard_map(monkeypatch: pytest.MonkeyPatch) -> None:
    with closing(create_snapshot_mario_env((1, 1), input_type="ram", checkpoint_interval=5)) as env:
        net = RAMDoubleDQN(feature_dim=32, hidden_dim=16, dropout=0)
        worker = TrainingWorker(env, DDQNLearner(net), buffer_capacity=128)
        actions = iter([0] * 26 + [3] * 27)
        monkeypatch.setattr(worker, "_get_action", lambda obs: next(actions))
        worker.collect(53)
        assert env.total_restores == 1
        assert worker._death_positions[(1, 1)] == [(315, 1)]
        assert worker._current_x == 40


def test_action_histogram_counted_each_control_twice_with_history() -> None:
    with closing(create_snapshot_mario_env((1, 1), input_type="ram", enabled=False)) as env:
        net = RAMDoubleDQN(feature_dim=32, hidden_dim=16, dropout=0)
        worker = TrainingWorker(env, DDQNLearner(net), buffer_capacity=128)
        worker.collect(5)
        assert len(worker._action_window) == 5
