"""Recovery training must preserve old checkpoints and isolate failure gradients."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.mcts.rollout import End
from mario_rl.models.level_policy import COUNTDOWN_SIZE
from mario_rl.models.level_policy import histories
from mario_rl.models.level_policy import load_policy
from mario_rl.models.level_policy import network
from mario_rl.models.level_policy import policy_inputs
from mario_rl.models.recovery import ACTIONS
from mario_rl.models.recovery import KEEP
from mario_rl.models.recovery import Correction
from mario_rl.models.recovery import RecoveryPolicy
from mario_rl.models.recovery import apply_correction
from mario_rl.training.interventions import explore
from mario_rl.training.recovery_data import fixed_length
from mario_rl.training.recovery_data import targets
from mario_rl.training.recovery_train import controls
from mario_rl.training.recovery_train import objectives
from scripts.calibrate_recovery import brier
from scripts.calibrate_recovery import coefficients
from scripts.calibrate_recovery import rescale


@pytest.mark.parametrize(
    ("end", "frames", "expected"),
    [
        (End.STALL, 60, (-1, -1)),
        (End.LIMIT, 96, (-1, 0)),
        (End.TIMEOUT, 95, (0, -1)),
        (End.DEATH, 96, (0, 1)),
        (End.DEATH, 97, (0, 0)),
        (End.WIN, 5, (1, 0)),
        (End.EARLY, 0, (-1, -1)),
    ],
)
def test_stalls_and_short_previews_are_censored_and_death_uses_96_actual_frames(
    end: End, frames: int, expected: tuple[int, int]
) -> None:
    assert targets({"outcome": end, "frames": frames, "ending_frames": 0}) == expected


def test_losing_controls_never_become_policy_targets_and_cutoffs_never_train_the_outcome() -> None:
    outputs = tuple(torch.zeros(2, n, requires_grad=True) for n in (ACTIONS + 1, ACTIONS, ACTIONS))
    pi, q, risk = objectives(
        outputs,
        torch.tensor([5]),
        torch.tensor([[0, 1, -1, -1, -1, -1, -1, -1.0]]),
        torch.tensor([[1, 0, -1, -1, -1, -1, -1, -1.0]]),
    )
    (pi + q + risk).backward()
    actions, finish, death = outputs
    assert actions.grad[1].count_nonzero() == 0
    assert actions.grad[0, 5] < 0
    assert finish.grad[1, 0] > 0 and finish.grad[1, 1] < 0
    assert death.grad[1, 0] < 0 and death.grad[1, 1] > 0
    assert death.grad[:, 2:].count_nonzero() == finish.grad[:, 2:].count_nonzero() == 0


def test_pretraining_and_corrector_agree_about_padding_before_the_first_64_decisions() -> None:
    actions = np.arange(128, dtype=np.uint8) % ACTIONS
    previous = np.array([fixed_length(actions[:t].tobytes()) for t in range(len(actions))])
    np.testing.assert_array_equal(controls(previous), histories(actions))


def test_recovery_weights_round_trip_and_leave_the_pretrained_observation_intact(tmp_path: Path) -> None:
    base = network(32, "cpu", COUNTDOWN_SIZE)
    base.timer_from_first_idle = False
    RAM = np.zeros((4, 2048), dtype=np.uint8)
    RAM[:, 0x7F9] = 9
    past = histories(np.array([1, 4, 0, 2])).copy()
    inputs = policy_inputs(base, RAM, past)
    head = Correction(32)
    policy = RecoveryPolicy(base, head, 0.5, True)
    obs = policy_inputs(policy, RAM, past)
    np.testing.assert_array_equal(obs[:, :COUNTDOWN_SIZE], inputs)
    assert obs[:, COUNTDOWN_SIZE:].any()
    x, h = torch.from_numpy(obs), torch.from_numpy(past)
    assert torch.equal(policy(x, h).argmax(1), base(torch.from_numpy(inputs), h).argmax(1))
    with torch.no_grad():
        head.out.bias[3] = 3
        head.out.bias[KEEP + 1] = 1
    path = tmp_path / "recovery.pt"
    torch.save(
        {
            "model": base.state_dict(),
            "width": 32,
            "recovery": {"weights": head.state_dict(), "width": 32, "estimates": True, "margin": 0.5},
        },
        path,
    )
    before = torch.random.get_rng_state()
    model = load_policy(str(path), "cpu")
    assert torch.equal(before, torch.random.get_rng_state())
    actual = model.analyze(x, h)
    assert actual[0].argmax(1).tolist() == [3] * 4
    for a, b in zip(actual, policy.analyze(x, h), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_keep_cannot_issue_a_ninth_button_and_the_margin_preserves_the_original_control() -> None:
    logits = torch.zeros(2, ACTIONS + 1)
    logits[:, 0] = torch.tensor([2.0, 5.0])
    logits[:, KEEP] = 1
    out = apply_correction(logits, torch.tensor([5, 6]), 2)
    assert out.shape == (2, 8)
    assert out.argmax(1).tolist() == [5, 0]


def test_exploration_always_changes_the_control_and_uses_fresh_trials_each_round() -> None:
    first = explore([(1, 1)], [1, 2], 30, 37, 1)
    assert first == explore([(1, 1)], [1, 2], 30, 37, 1)
    assert first != explore([(1, 1)], [1, 2], 30, 37, 2)
    assert all(t.execute(a) != a for t in first for a in range(ACTIONS))


@pytest.mark.parametrize(("head", "ceiling"), [(0, 0.09), (1, 0.18)])
def test_overconfident_estimates_on_unseen_self_play_raised_finish_and_death_errors(head: int, ceiling: float) -> None:
    # First 128 states in rounds two and three on Omen, each scored by the preceding model.
    with np.load(Path(__file__).parents[1] / "fixtures/branch-scores.npz") as data:
        x = data["scores"][:, :, :, head]
        y = data["labels"][:, :, :, head]
    a, b = coefficients(x[0], y[0])
    assert brier(x[1] * a + b, y[1]) < ceiling < brier(x[1], y[1])
    assert a > 0
    np.testing.assert_array_equal(x[1].argmax(1), (x[1] * a + b).argmax(1))
    assert coefficients(np.where(y[0] < 0, 100, x[0]), y[0]) == (a, b)


def test_calibrating_outcomes_preserves_all_nine_policy_logits_including_keep() -> None:
    layer = Correction(16)
    with torch.no_grad():
        layer.out.weight.copy_(torch.arange(layer.out.weight.numel()).view_as(layer.out.weight) / 400)
        layer.out.bias.copy_(torch.arange(layer.out.bias.numel()) / 25)
    inputs = torch.linspace(-1, 1, 32).view(2, 16)
    action, goal, danger = layer.out(inputs).split((ACTIONS + 1, ACTIONS, ACTIONS), dim=1)
    rescale(layer, [(0.8, -1.5), (0.25, 0.6)])
    actual, q, risk = layer.out(inputs).split((ACTIONS + 1, ACTIONS, ACTIONS), dim=1)
    assert torch.equal(actual, action)
    torch.testing.assert_close(q.sigmoid(), (goal * 0.8 - 1.5).sigmoid())
    torch.testing.assert_close(risk.sigmoid(), (danger * 0.25 + 0.6).sigmoid())
