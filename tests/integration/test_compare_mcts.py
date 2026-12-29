"""Search control, history and emulator replay checks."""

import numpy as np
import pytest
import torch

from mario_rl.environment.fceumm import BUTTONS, FRAME_SKIP, start
from mario_rl.models.level_policy import BASE_SIZE, SIZE, histories, network, observe
from mario_rl.models.ram_dqn import RAMDQNNet
from scripts.compare_mcts import learned
from scripts.compare_mcts import PER_PLAN, WIDTH, ChunkEnv, history, retained_steps, search, snapshot, verify


@pytest.mark.parametrize("count", [0, 1, 13, 64, 130])
def test_policy_gets_the_same_pre_action_history_as_training(count: int) -> None:
    actions = np.arange(count + 1, dtype=np.uint8) % len(BUTTONS)
    np.testing.assert_array_equal(history(bytes(actions[:-1])), histories(actions)[-1])


@pytest.mark.parametrize("rewinds", range(5))
def test_short_rewind_kept_mcts_trapped_at_the_1_1_bonus_exit(rewinds: int) -> None:
    # Observed decisions 120..220 of the seed 42 control on 1-1.
    xs = [0, 33, 72, 183, 226, 226, 226, 226, 226, 226, 226]
    remaining = retained_steps(len(xs), 6, rewinds)
    assert remaining >= 1 and xs[remaining - 1] < 226
    assert retained_steps(1, 0, rewinds) == 1


def alternating(ram: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    q = torch.zeros((1, len(BUTTONS)))
    q[0, 4 if not previous[0, -1, 4] else 3] = 1
    return q


@pytest.fixture
def jump(monkeypatch: pytest.MonkeyPatch) -> RAMDQNNet:
    model = network(64, "cpu")
    monkeypatch.setattr(model, "forward", alternating)
    return model


@pytest.mark.parametrize("size", [BASE_SIZE, SIZE])
def test_new_enemy_features_broke_guidance_from_the_earlier_ram_checkpoint(size: int) -> None:
    pytest.importorskip("mario_single_env")
    model = network(64, "cpu", size).eval()
    ram = start((1, 1)).ram_buffer().copy()
    previous = history(b"")
    with torch.inference_mode():
        direct = model(torch.from_numpy(observe(ram, size)[None]), torch.from_numpy(previous[None]))
        assert learned(model, ram, previous) == int(direct.argmax().item())


@pytest.mark.parametrize("level", [(1, 1), (2, 2), (8, 4)])
@pytest.mark.parametrize("guided", [False, True])
def test_branch_replayed_after_a_sibling_matches_every_ram_byte(
    level: tuple[int, int], guided: bool, jump: RAMDQNNet
) -> None:
    pytest.importorskip("mario_single_env")
    env = start(level)
    root = snapshot(env, b"")
    sim = ChunkEnv(env, level, jump if guided else None, 42)
    sim.begin(root, 0)
    assert sim.probs.sum() == pytest.approx(1.0)
    assert np.all(sim.probs > 0) and len(sim.probs) == WIDTH
    sim.step(0)
    child = sim.dump_state()
    if guided:
        assert child.actions == bytes([4, 3] * 5)
    sim.load_state(root)
    sim.step(2)
    sim.load_state(root)
    sim.cache.clear()
    sim.step(0)
    assert sim.current.actions == child.actions
    np.testing.assert_array_equal(sim.current.ram, child.ram)
    new = start(level)
    for action in child.actions:
        for _ in range(FRAME_SKIP):
            new.step_raw_render(BUTTONS[action])
    np.testing.assert_array_equal(new.ram_buffer(), child.ram)


def test_control_is_network_free_and_both_arms_charge_every_simulation(jump: RAMDQNNet) -> None:
    pytest.importorskip("mario_single_env")
    a, b = (search((1, 1), 1, model, 42, PER_PLAN) for model in (None, jump))
    assert a["initial"] == b["initial"]
    assert a["inferences"] == 0 < b["inferences"]
    assert a["simulations"] == b["simulations"] == PER_PLAN
    with pytest.raises(ValueError, match="No terminal flag"):
        verify((1, 1), 1, bytes([3]), True)
