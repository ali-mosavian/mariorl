"""Fight transitions verified against the cartridge, beginning at power-on."""

import os

import mario_single_env as native
import numpy as np
import pytest
from mario_single_env.punchout import Outcome
from mario_single_env.punchout import moves
from mario_single_env.punchout import observe
from mario_single_env.punchout import plan

from punchout.game import Match
from punchout.game import opening
from punchout.game import verify
from punchout.targets import continuations

pytestmark = pytest.mark.skipif(not os.environ.get("PUNCHOUT_ROM"), reason="PUNCHOUT_ROM not set")


def test_tko_used_to_skip_the_win_and_start_the_next_opponent() -> None:
    initial = opening(None)
    match = Match.restore(initial)
    # First-round TKO from search seed 110018, two frames after the bell.
    decisions = bytes.fromhex(
        "040803020a07040702010307080703080208010301080204020201030803050a0402030403070a07"
        "030008080004080a0a04000101040708000003080504030109050409080200040509050306030303"
        "050608070802050706050003070404070a00030109040904070906090404060a0509010503040401"
        "080503020301020a03070501000405030700090409080604030401040400010905050305"
    )
    match.send(0)
    match.send(0)
    for action in decisions:
        match.advance()
        match.act(action)
    assert match.fight.knocked == 3 and not match.finished
    match.advance()
    assert match.fight.outcome == Outcome.WON
    assert match.opponent == 0 and match.fight.seconds == 71
    verify(initial, match)


def test_a_points_loss_was_played_on_as_a_fresh_attempt_until_the_frame_limit() -> None:
    initial = opening(None)
    match = Match.restore(initial)
    ram = match.env.ram_buffer()
    # Dodge each attack without scoring. The game goes to the judges after round three.
    attacking = False
    dodge = -10
    while not match.finished and len(match.inputs) < 14500:
        match.advance()
        if match.finished:
            break
        if ram[0x97] and not attacking:
            dodge = len(match.inputs) + 20
        attacking = bool(ram[0x97])
        match.send(64 if 0 <= len(match.inputs) - dodge < 5 else 0)
    assert match.fight.outcome == Outcome.LOST
    assert match.summary()["round"] == 3
    assert match.fight.hp == match.fight.rival == 96
    assert match.score < 0
    verify(initial, match)


@pytest.mark.parametrize("length", (93, 127, 974))
def test_mistakes_stay_inside_short_wins_that_ended_before_decision_100(length: int) -> None:
    from punchout.robustness import interventions

    choices = interventions(length)
    assert len(set(choices)) == 5
    assert min(choices) == 0 and max(choices) < length


def test_quota_inside_an_expansion_does_not_leave_the_actor_on_the_losing_branch() -> None:
    initial = opening(None)
    match = Match.restore(initial)
    budget = native.FrameBudget(13)
    with pytest.raises(native.FrameLimit):
        budget.run(lambda: plan(match.env, 110001, 32, 7))
    assert (budget.used, budget.rendered) == (13, 0)
    np.testing.assert_array_equal(match.env.save_state(), initial.snapshot)


def test_all_rollout_edges_keep_their_visits_and_damage_even_outside_the_best_path() -> None:
    initial = opening(None)
    match = Match.restore(initial)
    # Wait until Glass Joe can land his first punch during the search.
    for _ in range(825):
        match.send(0)
    before = match.env.save_state()
    states, links, gains, leaves, path = plan(match.env, 110001, 64, 15)
    np.testing.assert_array_equal(match.env.save_state(), before)
    assert len(links) == len(states) == len(gains) > len(path)
    assert set(links[links[:, 0] == 0, 1]) == set(range(len(moves)))
    visits, risk = continuations(links, np.array([0, len(links)]), leaves[None])
    counts = np.zeros_like(visits)
    hits = np.zeros_like(visits)
    for leaf in leaves:
        node = leaf
        hurt = False
        while node:
            hurt |= links[node - 1, 4] > 0
            counts[node - 1] += 1
            hits[node - 1] += hurt
            node = links[node - 1, 0]
    assert len(leaves) == 64 and counts.max() > 1 and hits.sum() > 0
    np.testing.assert_array_equal(counts, visits)
    np.testing.assert_allclose(hits / counts, risk)
    with pytest.raises(ValueError, match="Visit counts"):
        continuations(links, np.array([0, len(links)]), leaves[None, :-1])


def test_conflicting_targets_cannot_silently_publish_an_actor_that_misses_the_route() -> None:
    import torch

    from punchout.policy import Network
    from punchout.targets import Examples
    from punchout.train import rehearse

    torch.set_num_threads(1)
    env = Match.restore(opening(None)).env
    state = np.frombuffer(observe(env), dtype=np.uint8)
    route = Examples(np.stack([state, state]), np.array([0, 1]))
    with pytest.raises(RuntimeError, match="margin"):
        rehearse(Network(), route, torch.device("cpu"))
