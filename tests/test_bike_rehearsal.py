"""Regression checks for preserving crash alternatives when rehearsing the standard starts."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from excitebike.branches import Outcome
from excitebike.targets import unsafe_actions


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ROUND"), reason="requires recorded self-play")
def test_a_crash_after_a_second_move_is_not_an_immediate_loss_for_the_first() -> None:
    root = Path(os.environ["EXCITEBIKE_ROUND"])
    for f in sorted((root / "demos").glob("*.npz"))[:32]:
        with np.load(f) as d, np.load(root / "branches" / f.name) as b:
            trace, outcomes = d["trace"], b["outcomes"]
            moves = trace["inputs"][:, :9]
            crash = outcomes[:, :9] == Outcome.CRASH
            early = crash & (moves[:, :, 1, 0] == 0)
            late = crash & (moves[:, :, 1, 0] != 0) & (moves[:, :, 2, 0] == 0)
            mixed = early.any(1) & ~early.all(1)
            if (mixed & late.any(1)).any():
                pairs = unsafe_actions(np.arange(len(trace)), trace, outcomes, horizon=1)
                np.testing.assert_array_equal(pairs[:, 0], np.flatnonzero(mixed))
                np.testing.assert_array_equal(pairs[:, 1:], early[mixed])
                return
    pytest.fail("No mixed immediate and later crashes in the recorded races")


def test_a_changed_throttle_invalidates_the_steering_comparison() -> None:
    from excitebike.rehearse import matched_loss

    scores = torch.zeros(2, 9, requires_grad=True)
    bad = torch.zeros_like(scores, dtype=torch.bool)
    bad[:, 0] = True
    throttle = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    matched_loss(scores, bad, throttle, torch.tensor([1, 1])).backward()
    assert scores.grad[0, 0] > 0
    assert (scores.grad[0, 1:] < 0).all()
    assert not scores.grad[1].any()


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_SELFPLAY"), reason="requires recorded recovery races")
def test_a_failed_race_supplies_its_actual_search_roots_even_when_most_moves_were_not_searched(tmp_path: Path) -> None:
    from excitebike.rehearse import positions

    source = Path(os.environ["EXCITEBIKE_SELFPLAY"])
    for f in sorted((source / "demos").glob("*.npz")):
        with np.load(f) as d, np.load(source / "branches" / f.name) as b:
            if int(d["rank"]) == 1:
                continue
            entries = b["indices"][:, :9]
            bad = (b["outcomes"][:, :9] == Outcome.CRASH) & (entries[:, :, 1] < 0)
            use = bad.any(1) & ~bad.all(1)
            if not use.any():
                continue
            for part in ("demos", "branches"):
                (tmp_path / part).mkdir()
                (tmp_path / part / f.name).symlink_to(source / part / f.name)
            ((ram, unsafe, pad),) = positions(tmp_path)
            np.testing.assert_array_equal(ram, b["states"][entries[use, 0, 0]])
            np.testing.assert_array_equal(unsafe, bad[use])
            np.testing.assert_array_equal(pad, d["trace"]["inputs"][use, 0, 0, 0])
            return
    pytest.fail("No recovery failures with immediate alternatives")


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the original policy")
def test_a_matched_control_runs_all_updates_even_if_the_start_already_succeeds() -> None:
    from excitebike.improve import preserve_starts
    from excitebike.policy import load

    net = load(Path(os.environ["EXCITEBIKE_ACTOR"]) / "policy.pt")
    source = Path(os.environ["EXCITEBIKE_DATA"])
    with np.load(source / "demos/A1-0-challenge.npz") as d:
        x, tiles = net.inputs(d["ram"][:12])
        actions = torch.from_numpy(d["actions"][:12]).long()
    assert preserve_starts(net, (x, tiles, actions)) == (0, 1.0)
    assert preserve_starts(net, (x, tiles, actions), steps=3) == (3, 1.0)
