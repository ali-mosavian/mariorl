"""Ambiguous jump releases in the headless search policy."""

from pathlib import Path

import numpy as np

from mario_rl.models.level_policy import histories


def test_identical_castle_positions_hid_the_release_and_killed_mario_in_1_4() -> None:
    # First 145 decisions of the seed 31 1-4 clear. The two RAM feature vectors coincide.
    actions = np.array(
        list(
            map(
                int,
                "44444444443333344444422222233333334443333333444444444444444444444433333333"
                "44444444333333334443333334444455544433334444444444444444444444444444443",
            )
        )
    )
    past = histories(actions)
    assert (actions[139], actions[144]) == (4, 3)
    assert not np.array_equal(past[139], past[144])
    assert not past[0].any()
    assert past[144, -1].argmax() == 4


def test_different_jumps_in_2_4_collided_when_the_model_saw_only_whole_pixel_positions() -> None:
    from mario_rl.models.level_policy import observe

    # Decision 163 after 10 or 13 idle frames. One route jumps in place, the other holds right and run.
    with np.load(Path(__file__).parents[1] / "fixtures/castle-2-4.npz") as data:
        jump, run = observe(data["ram"])
    assert not np.array_equal(jump, run)


def test_carried_score_changed_a_jump_to_a_run_at_x138_in_1_3() -> None:
    from mario_rl.models.level_policy import observe

    # Same first 16 controls and same encounter after 0 or 128 idle frames at the start of 1-1.
    with np.load(Path(__file__).parents[1] / "fixtures/entry-1-3.npz") as data:
        original, delayed = observe(data["ram"])
        assert np.array_equal(original, delayed)
        legacy = observe(data["ram"], 1216)
        assert np.flatnonzero(legacy[0] != legacy[1]).tolist() == [837, 845, 846, 853, 855]


def test_loading_a_checkpoint_reinitialized_every_weight_and_changed_the_next_random_action(tmp_path: Path) -> None:
    import torch

    from mario_rl.models.level_policy import load_policy
    from mario_rl.models.level_policy import network

    original = network(16, "cpu")
    path = tmp_path / "policy.pt"
    torch.save({"width": 16, "model": original.state_dict()}, path)
    state = torch.random.get_rng_state()
    restored = load_policy(str(path), "cpu")
    assert torch.equal(torch.random.get_rng_state(), state)
    for key, value in original.state_dict().items():
        assert value.equal(restored.state_dict()[key])


def test_invalid_checkpoint_must_not_disable_initialization_for_subsequent_training(tmp_path: Path) -> None:
    import pytest
    import torch

    from mario_rl.agent.ddqn_net import get_skip_weight_init
    from mario_rl.models.level_policy import load_policy

    path = tmp_path / "unknown.pt"
    torch.save({"width": 16, "model": {"backbone.fc1.weight": torch.ones(16, 1)}}, path)
    original = get_skip_weight_init()
    with pytest.raises(ValueError, match="Unknown RAM feature count"):
        load_policy(str(path), "cpu")
    assert get_skip_weight_init() == original
