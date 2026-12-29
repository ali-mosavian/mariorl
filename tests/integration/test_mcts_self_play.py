"""MCTS decisions must have the same inputs and consequences in search and in a live game."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.environment.fceumm import start
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import enter_level
from mario_rl.models.level_policy import COUNTDOWN_SIZE
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.level_policy import SIZE
from mario_rl.models.level_policy import load_policy
from mario_rl.models.level_policy import network
from mario_rl.models.level_policy import observe
from mario_rl.models.level_policy import policy_inputs
from mario_rl.training.mcts_targets import replay_roots
from scripts.compare_mcts import history
from scripts.compare_mcts import learned
from scripts.compare_mcts import outcome
from scripts.compare_mcts import snapshot
from scripts.evaluate_levels import confirm_finish
from scripts.mcts_self_play import play
from scripts.train_self_imitation import episode
from scripts.train_self_imitation import samples

pytest.importorskip("mario_single_env")


def test_search_carries_the_one_life_game_into_1_2_without_rewinding_its_nes(monkeypatch: pytest.MonkeyPatch) -> None:
    live = power_on()
    enter_level(live, (1, 1))
    assert idle(live, 4)
    controls = (Path(__file__).parents[1] / "fixtures/power-1-1.txt").read_text().strip()
    for action in map(int, controls):
        advance(live, action)
    assert confirm_finish(live, (1, 1), False)[0]
    enter_level(live, (1, 2))
    assert not np.array_equal(live.ram_buffer(), start((1, 2)).ram_buffer())

    reference = power_on()
    reference.load_state(live.save_state())
    restore = type(live).load_state

    def checked(env: object, state: np.ndarray) -> None:
        assert env is not live
        restore(env, state)

    monkeypatch.setattr(type(live), "load_state", checked)
    result = play((1, 2), 0, None, 527, cap=10, campaign_env=live)
    assert result["simulations"] == 16 and len(result["actions"]) == 10
    for action in result["actions"]:
        advance(reference, action)
    np.testing.assert_array_equal(live.ram_buffer(), reference.ram_buffer())


def test_5_4_death_two_frames_after_the_axe_blocked_the_whole_self_play_update() -> None:
    record = Path(__file__).parents[1] / "fixtures/axe-5-4.json"
    row = json.loads(record.read_text())
    env = start((5, 4))
    assert idle(env, row["delay"])
    for action in row["actions"]:
        advance(env, action)
    assert env.flag_get and not env.is_dying
    clear, _, frames = confirm_finish(env, (5, 4), False)
    assert not clear and frames == 2 and env.is_dying
    states, _, visits = replay_roots(record)
    assert len(states) == len(visits) == 4


def test_5_4_axe_before_death_must_not_train_as_a_win() -> None:
    row = json.loads((Path(__file__).parents[1] / "fixtures/axe-5-4.json").read_text())
    with pytest.raises(ValueError, match="failed to reproduce"):
        episode(row)


def test_search_mistook_the_5_4_axe_for_a_win_two_frames_before_death() -> None:
    row = json.loads((Path(__file__).parents[1] / "fixtures/axe-5-4.json").read_text())
    env = start((5, 4))
    assert idle(env, row["delay"])
    for action in row["actions"]:
        advance(env, action)
    before = env.ram_buffer().copy()
    assert outcome(env, (5, 4)) == (True, False)
    np.testing.assert_array_equal(env.ram_buffer(), before)


def test_search_could_not_use_the_swimmer_that_waited_for_the_clock() -> None:
    model = network(64, "cpu", COUNTDOWN_SIZE).eval()
    ram = start((2, 2)).ram_buffer().copy()
    past = history(bytes(HISTORY))
    inputs = observe(ram, COUNTDOWN_SIZE, history=past)
    with torch.inference_mode():
        q = model(torch.from_numpy(inputs[None]), torch.from_numpy(past[None]))
        assert learned(model, ram, past) == q.argmax().item()


def test_padded_history_hid_the_clock_in_2_2_and_a_sixteen_frame_delay_killed_mario_at_x282() -> None:
    level = (2, 2)
    controls = list(map(int, (Path(__file__).parents[1] / "fixtures/swim-2-2.txt").read_text().strip()))
    env = start(level)
    assert idle(env, 615)
    for action in controls:
        if advance(env, action):
            break
    assert env.is_dying and env.x_pos == 282

    states, past, _, _ = episode({"level": level, "delay": 359, "actions": [0] * 60 + controls})
    env = start(level)
    assert idle(env, 344 + 60 * 4)
    assert env.time == 371
    earlier = observe(env.ram_buffer(), COUNTDOWN_SIZE, history=past[60])
    assert not np.array_equal(earlier, states[60])
    assert np.packbits(states[60, SIZE:] != 0).tolist() == [3, 7, 0]
    assert np.packbits(earlier[SIZE:] != 0).tolist() == [3, 7, 1]


def test_original_timer_checkpoints_still_receive_their_training_inputs(tmp_path: Path) -> None:
    model = network(16, "cpu", COUNTDOWN_SIZE)
    weights = {"model": model.state_dict(), "width": 16}
    path = tmp_path / "policy.pt"
    ram = start((2, 2)).ram_buffer().copy()
    controls = (b"", bytes(1), bytes(60), bytes(HISTORY), b"\x03" + bytes(60))
    past = np.stack([history(a) for a in controls])
    states = np.stack([ram] * len(past))
    for metadata, visible in [
        ({}, [False, False, False, True, False]),
        ({"timer_from_first_idle": True}, [False, True, True, True, False]),
    ]:
        torch.save(weights | metadata, path)
        restored = load_policy(str(path), "cpu")
        observed = policy_inputs(restored, states, past)
        assert observed[:, SIZE:].any(axis=1).tolist() == visible
        for batched, previous in zip(observed, past, strict=True):
            np.testing.assert_array_equal(policy_inputs(restored, ram, previous), batched)


@pytest.mark.parametrize(("level", "seed"), [((2, 2), 47), ((3, 3), 324)])
def test_search_interrupted_a_winning_wait_or_replaced_the_first_move_left(
    level: tuple[int, int], seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    buttons = (Path(__file__).parents[1] / f"fixtures/departure-{level[0]}-{level[1]}.txt").read_text().strip()
    controls = bytes(map(int, buttons))
    env = start(level)
    assert idle(env, 12)
    policy = {}
    for i, action in enumerate(controls[:200]):
        prev = history(controls[:i])
        key = observe(env.ram_buffer(), COUNTDOWN_SIZE, history=prev).tobytes() + prev.tobytes()
        assert policy.setdefault(key, action) == action
        advance(env, action)

    def fitted(model: object, ram: np.ndarray, previous: np.ndarray) -> int:
        key = observe(ram, COUNTDOWN_SIZE, history=previous).tobytes() + previous.tobytes()
        return policy.get(key, 0)

    monkeypatch.setattr("scripts.compare_mcts.learned", fitted)
    result = play(level, 12, object(), seed, cap=150)
    assert bytes(result["actions"]) == controls[:150]
    assert result["simulations"] == 0


def test_search_still_intervenes_when_the_policy_never_leaves_spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scripts.compare_mcts.learned", lambda *args: 0)
    result = play((1, 1), 0, object(), 42, cap=40)
    assert result["simulations"] > 0
    assert result["x"] > 40


def test_search_replaced_a_safe_jump_at_decision_70_and_killed_a_2_1_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    # First policy fitted to the unguided search, 448 controls from the d=0 tree.
    buttons = (Path(__file__).parents[1] / "fixtures/mcts-2-1.txt").read_text().strip()
    with np.load(Path(__file__).parents[1] / "fixtures/search-2-1.npz") as f:
        policy = dict(zip(map(bytes, f["keys"]), f["answers"].tolist(), strict=True))
    env = start((2, 1))
    controls = bytearray()
    for action in map(int, buttons):
        state = env.ram_buffer().tobytes() + history(bytes(controls)).tobytes()
        key = hashlib.blake2b(state, digest_size=16).digest()
        assert policy.setdefault(key, action) == action
        advance(env, action)
        controls.append(action)
    assert env.flag_get

    def fitted(model: object, ram: np.ndarray, previous: np.ndarray) -> int:
        key = hashlib.blake2b(ram.tobytes() + previous.tobytes(), digest_size=16).digest()
        return policy[key]

    monkeypatch.setattr("scripts.compare_mcts.learned", fitted)
    result = play((2, 1), 0, object(), 46, cap=100)
    assert result["actions"] == list(map(int, buttons[:100]))
    assert result["interventions"] == 0


def test_8_1_logged_zero_interventions_when_search_changed_the_second_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    with np.load(Path(__file__).parents[1] / "fixtures/search-8-1.npz") as f:
        policy = dict(zip(map(bytes, f["keys"]), f["answers"].tolist(), strict=True))

    def fitted(model: object, ram: np.ndarray, previous: np.ndarray) -> int:
        key = hashlib.blake2b(ram.tobytes() + previous.tobytes(), digest_size=16).digest()
        return policy[key]

    monkeypatch.setattr("scripts.compare_mcts.learned", fitted)
    result = play((8, 1), 12, object(), 342, cap=1100)
    assert result["x"] == 656
    assert result["interventions"] == 1
    last = result["plans"][-1]
    chosen = result["actions"][last["at"] :]
    assert chosen[:10] == last["greedy"][:10]
    assert len(last["greedy"]) == 51 - last["at"]
    assert chosen[: len(last["greedy"])] != last["greedy"]


def test_wrong_lane_in_4_4_awarded_65531_pixels_for_going_backwards() -> None:
    buttons = (Path(__file__).parents[1] / "fixtures/loop-4-4.txt").read_text().strip()
    env = start((4, 4))
    for action in map(int, buttons):
        assert not advance(env, action)
    # Screen starts at -124 and Mario is 119 pixels into the viewport.
    ram = env.ram_buffer()
    assert (ram[0x71A], ram[0x71C], ram[0x86]) == (255, 132, 251)
    assert snapshot(env, bytes(map(int, buttons))).x == -5


def test_shorter_win_taught_opposite_first_buttons_on_identical_4_1_starts(tmp_path: Path) -> None:
    traces = json.loads((Path(__file__).parents[1] / "fixtures/mcts-4-1.json").read_text())
    for i, (delay, actions) in enumerate(traces):
        record = {"level": [4, 1], "delay": delay, "actions": list(map(int, actions))}
        (tmp_path / f"4-1-{i}.json").write_text(json.dumps(record))
    states, past, buttons, _ = samples([tmp_path], "cpu")
    first, second = torch.where(~past.bool().any(dim=(1, 2)))[0].tolist()
    assert first == 0
    torch.testing.assert_close(states[0], states[second])
    torch.testing.assert_close(past[0], past[second])
    assert buttons[0].item() == buttons[second].item()


def test_standalone_1_2_taught_the_opposite_jump_from_the_campaign_at_decision_43(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import train_self_imitation as training

    levels = ((1, 1), (1, 2))
    monkeypatch.setattr(training, "LEVELS", levels)
    traces = json.loads((Path(__file__).parents[1] / "fixtures/mcts-1-2.json").read_text())
    for i, controls in enumerate(traces):
        trial = {"level": levels[int(i > 0)], "campaign": i < 2, "delay": 0, "actions": list(map(int, controls))}
        (tmp_path / f"case-{i}.json").write_text(json.dumps(trial))
    states, past, buttons, _ = samples([tmp_path], "cpu", campaign=True)
    single, first, second = torch.where(~past.bool().any(dim=(1, 2)))[0].tolist()
    assert first - single >= 333 and second == first + len(traces[0])
    torch.testing.assert_close(states[single + 43], states[second + 43])
    torch.testing.assert_close(past[single + 43], past[second + 43])
    assert buttons[single + 43].item() == buttons[second + 43].item()


def test_search_votes_supervise_buttons_before_each_move_even_when_the_attempt_fails(tmp_path: Path) -> None:
    record = play((1, 1), 0, None, 42, cap=20)
    assert not record["clear"] and record["simulations"] == 32
    path = tmp_path / "attempt.json"
    path.write_text(json.dumps(record))
    states, past, policies = replay_roots(path)
    assert states.shape == (2, COUNTDOWN_SIZE)
    env = start((1, 1))
    for action in record["actions"][:10]:
        advance(env, action)
    np.testing.assert_array_equal(past[1], history(bytes(record["actions"][:10])))
    np.testing.assert_array_equal(states[1], observe(env.ram_buffer(), COUNTDOWN_SIZE, history=past[1]))
    assert not past[0].any()
    assert policies.shape == (2, 8)
    np.testing.assert_allclose(policies.sum(axis=1), 1.0)
    for plan, votes in zip(record["plans"], policies, strict=True):
        np.testing.assert_equal(votes * 16, plan["visits"])
        assert votes[record["actions"][plan["at"]]] > 0
    record["simulations"] -= 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="disagree"):
        replay_roots(path)
