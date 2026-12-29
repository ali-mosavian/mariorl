"""Replay the January action-history agent's 1-1 clear through the training paths."""

from contextlib import closing
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from mario_rl.agent.ddqn_net import DoubleDQN
from mario_rl.core.config import LEVEL_DISCOUNT
from mario_rl.core.env_runner import EnvRunner
from mario_rl.core.replay_buffer import ReplayBuffer
from mario_rl.core.types import Transition
from mario_rl.environment.factory import create_mario_env
from mario_rl.environment.factory import create_ram_env
from mario_rl.environment.snapshot_wrapper import create_snapshot_mario_env
from mario_rl.models.ram_dqn import RAMDoubleDQN

# checkpoint_840000, argmax from reset, one digit per four NES frames.
CLEAR = tuple(
    map(
        int,
        (
            "25525330551325133152233335302620011122255334111333011333223332253523023551031321333133225520210"
            "22506222540105255245220232420400111653000352224133115030031324201331600306310215030311033303253"
            "10252400013423250165055220640242125015506526402031302520250656442011053052602106330132525250405"
            "21313532225111113213310121233000112301033314152224542552452424552245425215442244110001122232324"
            "03211531511351153313122221101245540045253332225323352116010562016206530112025252013251201533352"
            "22333115253035321201121221112232266622266652655555255012203233333455525251331544"
        ),
    )
)


@pytest.mark.parametrize("gamma", [0.99, 0.997])
def test_discounted_1_1_clear_scored_below_six_of_32_failed_attempts(gamma: float) -> None:
    with closing(create_mario_env((1, 1), gamma=gamma)) as env:
        env.reset()
        score = 0.0
        for i, action in enumerate(CLEAR):
            _, reward, done, truncated, info = env.step(action)
            score += gamma**i * reward
            if done or truncated:
                break
    assert info["flag_get"] and i == len(CLEAR) - 1
    assert score == pytest.approx(501 * gamma**i - 1)
    assert score > 0


@pytest.mark.parametrize("ram", [True, False], ids=["ram", "pixels"])
def test_standalone_ddqn_discounted_the_last_jump_more_than_the_level_reward(
    ram: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    create = create_ram_env if ram else create_mario_env
    with closing(create((1, 1), action_history_len=0)) as env:
        env.reset()
        for action in CLEAR[:-2]:
            obs, _, _, _, info = env.step(action)
        before = torch.tensor(np.asarray(obs))[None]
        obs, reward, terminated, truncated, _ = env.step(CLEAR[-2])
        assert not terminated and not truncated
        after = torch.tensor(np.asarray(obs))[None]
        _, finish, done, _, final = env.step(CLEAR[-1])
        assert done and final["flag_get"]

    model = RAMDoubleDQN(action_history_len=0) if ram else DoubleDQN(tuple(before.shape[1:]), 7, action_history_len=0)
    monkeypatch.setattr(model.target, "forward", lambda *_: torch.full((1, 7), float(finish)))
    _, stats = model.compute_loss(before, torch.tensor([CLEAR[-2]]), torch.tensor([reward]), after, torch.zeros(1))
    expected = 501 * LEVEL_DISCOUNT - 1 - 0.05 * (info["x_pos"] - 40)
    assert stats["target_q_mean"] == pytest.approx(expected)


def test_held_jump_at_the_first_pipe_had_identical_pixels_to_a_release_and_stalled_at_434() -> None:
    def trial(last: int) -> tuple[np.ndarray, list[int], int]:
        with closing(create_snapshot_mario_env((1, 1), enabled=False)) as env:
            env.reset()
            for action in [3] * 12 + [4] * 37 + [last]:
                obs, _, _, _, info = env.step(action)
            frames = np.asarray(obs).copy()
            past = info["action_history"].argmax(axis=1).tolist()
            for _ in range(20):
                _, _, done, truncated, info = env.step(4)
                assert not done and not truncated
            return frames, past, info["x_pos"]

    held, before, stopped = trial(4)
    released, after, crossed = trial(3)
    np.testing.assert_array_equal(held, released)
    assert (stopped, crossed) == (434, 592)
    assert before == [4, 4, 4, 4] and after == [4, 4, 4, 3]


def test_clear_without_action_history_was_missing_from_priority_replay() -> None:
    with closing(create_mario_env((1, 1), action_history_len=0)) as env:
        actions = iter(CLEAR)
        runner = EnvRunner(env, action_fn=lambda _: next(actions))
        transitions, info = runner.collect_with_info(len(CLEAR))
    assert info["episode_end_infos"][0]["flag_get"]
    assert transitions[-1].done and transitions[-1].flag_get
    replay = ReplayBuffer(capacity=1024, obs_shape=(4, 64, 64), protected_capacity=1024, n_step=3, alpha=0.6)
    with replay.episode() as episode:
        for transition in transitions:
            episode.add(transition)
    assert replay.positive_reward_count == len(CLEAR)
    assert np.count_nonzero(replay._flag_gets) == 1
    tree = replay._main._tree
    assert tree.tree[replay.capacity + len(CLEAR) - 2] == pytest.approx(tree.tree[replay.capacity - 1] * 50)


def test_flag_boost_was_also_counted_as_a_death_and_leaked_to_future_samples() -> None:
    replay = ReplayBuffer(capacity=16, obs_shape=(3,), protected_capacity=16, alpha=0.6)
    state = np.array([4, 3, 4], dtype=np.uint8)
    ordinary = Transition(state, 4, 0.1, state, False)
    replay.add(ordinary)
    replay.add(Transition(state, 4, 344.0, state, True, flag_get=True))
    leaves = replay._main._tree.tree[15:]
    assert leaves[1] / leaves[0] == pytest.approx(50)
    replay.update_priorities(np.array([15, 16]), np.array([2.0, 2.0]))
    replay.add(ordinary)
    assert leaves[1] / leaves[0] == pytest.approx(50)
    assert leaves[2] == pytest.approx(leaves[0])


def test_restored_death_must_not_be_protected_as_part_of_a_subsequent_clear() -> None:
    replay = ReplayBuffer(capacity=16, obs_shape=(3,), protected_capacity=16)
    state = np.array([4, 3, 4], dtype=np.uint8)
    with replay.episode() as episode:
        episode.add(Transition(state, 3, -500.0, state, True))
        episode.add(Transition(state, 4, 344.0, state, True, flag_get=True))
    assert replay.positive_reward_count == 1


def test_stalling_by_going_left_must_not_beat_a_faster_death() -> None:
    from mario_rl.environment.level_reward import level_reward

    immediate = level_reward(40, 40, True, False)
    delayed = sum(0.997**i * level_reward(40, 40, False, False) for i in range(500)) + 0.997**500 * immediate
    assert delayed == pytest.approx(immediate)
    assert immediate < 0


def test_fast_death_cannot_earn_positive_return_from_progress() -> None:
    with closing(create_mario_env((1, 1), sum_rewards=True)) as env:
        env.reset()
        rewards = []
        for _ in range(120):
            _, r, done, truncated, info = env.step(3)
            rewards.append(r)
            if done or truncated:
                break
    assert done and not info["flag_get"]
    assert sum(0.997**i * r for i, r in enumerate(rewards)) == pytest.approx(-1)


@pytest.mark.parametrize("kind", ["frames", "ram"])
def test_jump_release_was_invisible_to_ram_workers(kind: str) -> None:
    with closing(create_snapshot_mario_env((1, 1), input_type=kind, action_history_len=12, enabled=False)) as env:
        _, info = env.reset()
        assert not info["action_history"].any()
        env.step(4)
        _, _, _, _, info = env.step(3)
        assert info["action_history"].shape == (12, 7)
        assert info["action_history"][-2:, :].argmax(axis=1).tolist() == [4, 3]
        assert not env.reset()[1]["action_history"].any()


def test_stale_batched_ram_reported_world_one_and_two_free_points_on_reset() -> None:
    from gym_super_mario_bros.smb_game import LevelMode
    from mario_rl.environment.threaded_levels import ThreadedLevels

    with closing(ThreadedLevels(1, LevelMode.SINGLE, (2, 2), 4)) as env:
        _, info = env.reset()
        assert (info["world"][0], info["stage"][0], info["x_pos"][0]) == (2, 2, 40)
        assert env.step(np.array([0], dtype=np.uint8))[1][0] == pytest.approx(-0.003)


def test_native_workers_burned_entire_cores_while_ppo_was_updating() -> None:
    from gym_super_mario_bros.roms import rom_path
    from nes_py import emulator

    if not getattr(emulator, "LEVEL_EPISODES", False):
        pytest.skip("Requires the Omen native backend")
    with closing(emulator.VectorEmulator(rom_path(False, "vanilla"), 4)) as env:
        env.step(np.zeros(4, dtype=np.uint8))
        before = time.process_time()
        time.sleep(0.25)
        assert time.process_time() - before < 0.1
        env.step(np.zeros(4, dtype=np.uint8))
        assert all(w["calls"] == 2 for w in env.get_worker_timing_stats())


def test_threaded_ppo_lost_a_flag_and_charged_for_the_clock_countdown(monkeypatch: pytest.MonkeyPatch) -> None:
    from gym_super_mario_bros.smb_game import LevelMode
    from scripts.ppo_vec_threaded import VectorMarioEnv

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    with closing(VectorMarioEnv(2, LevelMode.SINGLE, target=(1, 1), device="cpu", action_history_len=12)) as env:
        env.reset()
        second_died = False
        rewards = []
        for action in CLEAR:
            _, reward, done, _, info = env.step(np.array([action, 3]))
            rewards.append(reward[0])
            if done[1]:
                second_died = True
                assert not info["flag_get"][1]
                assert reward[1] < 0
                assert not info["action_history"][1].any()
            if done[0]:
                break
    assert done[0] and info["flag_get"][0]
    assert second_died
    assert info["final_info"][0]["stage"] == 1
    assert info["final_info"][0]["time"] == 290
    assert sum(0.997**i * r for i, r in enumerate(rewards)) == pytest.approx(501 * 0.997 ** (len(rewards) - 1) - 1)


def test_snapshot_clock_never_reached_500_on_a_400_tick_countdown() -> None:
    with closing(create_snapshot_mario_env((1, 1))) as env:
        env.reset()
        saved = []
        for action in CLEAR[:85]:
            _, _, done, _, info = env.step(action)
            assert not done
            if info["snapshot_saved"]:
                saved.append(info["time"])
        assert saved == [395, 390, 385]


def test_coordinators_difficulty_file_never_triggered_a_checkpoint_before_the_goomba(tmp_path: Path) -> None:
    from mario_rl.metrics.levels import DifficultyHotspotAggregate

    path = tmp_path / "difficulty_hotspots.json"
    aggregate = DifficultyHotspotAggregate.load_or_create(path)
    aggregate.record_deaths_batch("1-1", [315, 315])
    aggregate.save()
    with closing(
        create_snapshot_mario_env((1, 1), input_type="ram", checkpoint_interval=500, hotspot_path=path)
    ) as env:
        env.reset()
        for _ in range(40):
            _, _, done, _, info = env.step(3)
            if info["snapshot_saved"] or done:
                break
        assert info["snapshot_saved"] and 175 <= info["x_pos"] < 300
        checkpoint = info["x_pos"]
        for _ in range(30):
            _, _, done, _, info = env.step(3)
            if "attempt" in info:
                break
        assert not done and info["snapshot_restored"]
        assert info["x_pos"] == checkpoint < info["attempt"].x_pos


def test_expired_clock_restored_the_last_five_seconds_four_times_as_enemy_deaths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mario_rl.distributed.training_worker import TrainingWorker
    from mario_rl.learners.ddqn import DDQNLearner
    from mario_rl.models.ram_dqn import RAMDoubleDQN

    with closing(create_snapshot_mario_env((1, 1), input_type="ram")) as env:
        net = RAMDoubleDQN(feature_dim=32, hidden_dim=16, dropout=0)
        worker = TrainingWorker(env, DDQNLearner(net), buffer_capacity=128)
        monkeypatch.setattr(worker, "_get_action", lambda obs: 0)
        cycle = worker.collect(2010)
        assert not worker._death_positions
        assert cycle["episodes_completed"] == 1
        assert cycle["episode_end_infos"][0]["attempt"].timeouts == 1
        assert env.total_restores == 0


def test_snapshot_retries_were_indistinguishable_from_fresh_attempts() -> None:
    with closing(create_snapshot_mario_env((1, 1), input_type="ram")) as env:
        env.reset()
        attempts = []
        for frame in range(150):
            _, _, done, _, info = env.step(0 if frame < 26 else 3)
            if info.get("actual_death"):
                attempt = info["attempt"]
                attempts.append(attempt)
                assert attempt.x_pos == info.get("death_position", info["x_pos"])
                if len(attempts) == 2:
                    break
            assert not done
        assert [attempt.restored for attempt in attempts] == [False, True]


def test_retry_speed_included_the_237_pixels_before_the_checkpoint() -> None:
    with closing(create_snapshot_mario_env((1, 1), input_type="ram", checkpoint_interval=2)) as env:
        _, start = env.reset()
        attempts = []
        for _ in range(45):
            _, _, _, _, info = env.step(3)
            if info.get("actual_death"):
                attempts.append((info["attempt"], info["x_pos"]))
                if len(attempts) == 2:
                    break
    (first, checkpoint), (retry, _) = attempts
    assert first.x_pos == retry.x_pos == 315
    assert checkpoint == 237
    assert retry.speed == pytest.approx(retry.x_pos - checkpoint)
    assert first.speed == pytest.approx((first.x_pos - start["x_pos"]) / 5)


@pytest.mark.parametrize("kind", ["frames", "ram"])
def test_restore_combined_the_previous_frame_with_controls_and_distance_from_death(kind: str) -> None:
    with closing(
        create_snapshot_mario_env((1, 1), input_type=kind, checkpoint_interval=5, action_history_len=12)
    ) as env:
        env.reset()
        seen = {}
        for step in range(65):
            obs, reward, done, _, info = env.step(0 if step < 26 else 3)
            if info["snapshot_restored"] or done:
                break
            if info["snapshot_saved"]:
                seen[info["time"]] = (obs.copy(), info.copy(), step)
            if step == 26:
                expected = (obs.copy(), reward, info["action_history"])
        assert info["snapshot_restored"] and info["actual_death"] and not done
        assert info["death_position"] > 300
        saved_obs, saved, saved_step = seen[info["time"]]
        assert info["x_pos"] == saved["x_pos"]
        np.testing.assert_array_equal(obs, saved_obs)
        np.testing.assert_array_equal(info["action_history"], saved["action_history"])
        for i in range(saved_step + 1, 27):
            obs, reward, done, _, info = env.step(0 if i < 26 else 3)
        np.testing.assert_array_equal(obs, expected[0])
        assert reward == pytest.approx(expected[1])
        np.testing.assert_array_equal(info["action_history"], expected[2])


@pytest.mark.parametrize("target", ["1,1", "sequential"])
def test_ppo_logging_lost_deaths_and_reset_the_last_levels_controls_before_recording_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str
) -> None:
    import csv
    import json

    from click.testing import CliRunner
    from scripts import ppo_vec_threaded as ppo

    monkeypatch.setattr(ppo, "get_device", lambda: "cpu")
    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    won = target == "sequential"
    actions = CLEAR if won else [3] * 32
    inputs = iter(actions)
    monkeypatch.setattr(
        torch.distributions.Categorical, "sample", lambda self: torch.full(self.batch_shape, next(inputs, 0))
    )
    result = CliRunner().invoke(
        ppo.main,
        [
            "--envs",
            "1",
            "--profile",
            "--steps",
            str(len(actions)),
            "--rollout-steps",
            str(len(actions)),
            "--level",
            target,
            "--minibatch-size",
            "37" if won else "32",
            "--update-epochs",
            "1",
            "--save-dir",
            str(tmp_path),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    with next(tmp_path.rglob("worker_0.csv")).open() as f:
        last = list(csv.DictReader(f))[-1]
    assert (int(last["episodes"]), int(last["deaths"]), int(last["flags"])) == (1, int(not won), int(won))
    assert float(last["action_dist"].split(",")[3]) == pytest.approx(100 * actions.count(3) / len(actions), abs=0.1)
    with next(tmp_path.rglob("attempts_0.csv")).open() as f:
        (row,) = csv.DictReader(f)
    assert (row["world"], row["stage"], int(row["flags"]), int(row["deaths"])) == ("1", "1", int(won), int(not won))
    # Speed used to include the 40 pixels before spawn.
    assert float(row["speed"]) == pytest.approx((int(row["x_pos"]) - 40) / (110 if won else 5))
    assert next(tmp_path.rglob("levels.csv")).read_text().splitlines()[-1] == f"1-1,{int(won)},1,{int(won) * 100}.00"
    timing = json.loads(next(tmp_path.rglob("timing.jsonl")).read_text())
    assert timing["decisions"] == len(actions)
    assert 0 < timing["backend_seconds"] <= timing["step_seconds"] <= timing["rollout_seconds"]
    assert timing["update_seconds"] > 0


def test_priority_boost_vanished_after_a_death_was_sampled_once() -> None:
    replay = ReplayBuffer(capacity=16, obs_shape=(3,), protected_capacity=16, alpha=0.6)
    state = np.array([4, 3, 4], dtype=np.uint8)
    replay.add(Transition(state, 4, 0.1, state, False))
    replay.add(Transition(state, 4, -10.0, state, True))
    leaves = replay._main._tree.tree[15:]
    assert leaves[1] / leaves[0] == pytest.approx(10)
    replay.update_priorities(np.array([15, 16]), np.array([2.0, 2.0]))
    assert leaves[1] / leaves[0] == pytest.approx(10)


def test_passing_a_death_hotspot_crashed_protected_replay() -> None:
    replay = ReplayBuffer(capacity=16, obs_shape=(3,), protected_capacity=16, alpha=0.6)
    replay.set_difficulty_ranges({"1-1": [(311, 349)]})
    state = np.array([4, 3, 4], dtype=np.uint8)
    replay.add(Transition(state, 4, 0.1, state, False, level_id="1-1", x_pos=318))
    assert replay.difficult_success_count == 1


def test_seven_actions_could_not_enter_the_vertical_pipes_in_8_4(monkeypatch: pytest.MonkeyPatch) -> None:
    from gym_super_mario_bros.smb_game import LevelMode
    from scripts.ppo_vec_threaded import VectorMarioEnv

    monkeypatch.setattr(torch, "compile", lambda module, **kwargs: module)
    with closing(create_snapshot_mario_env((8, 4), input_type="ram", enabled=False)) as env:
        env.reset()
        assert env.action_space.contains(7)
        assert env.step(7)[-1]["action_history"][-1, 7] == 1
        assert env.env.env.get_wrapper_attr("get_action_meanings")()[7] == "down"

    with closing(VectorMarioEnv(1, LevelMode.SINGLE, target=(8, 4), device="cpu")) as env:
        env.reset()
        assert env.single_action_space.contains(7)
        assert env.ACTION_MAP[7] == 32
        assert env.step(np.array([7]))[-1]["action_history"][0, -1, 7] == 1


def test_random_level_env_keeps_history_width_for_seven_action_checkpoints() -> None:
    with closing(create_snapshot_mario_env("random", input_type="ram", enabled=False, pipes=False)) as env:
        _, info = env.reset()
        assert env.action_space.n == 7
        assert info["action_history"].shape == (4, 7)


def test_300_tick_level_was_charged_100_extra_ticks_by_ppo_speed_stats() -> None:
    from gym_super_mario_bros.smb_game import LevelMode
    from mario_rl.environment.threaded_levels import ThreadedLevels

    with closing(ThreadedLevels(1, LevelMode.SINGLE, (1, 3), 4)) as env:
        _, initial = env.reset()
        start = int(initial["time"][0])
        assert start == 300
        for _ in range(120):
            _, _, done, info = env.step(np.array([130], dtype=np.uint8))
            if done[0]:
                break
        assert done[0]
        record = info["final_info"][0]
        assert record["elapsed_ticks"] == start - record["time"]
        assert record["elapsed_ticks"] < 100
