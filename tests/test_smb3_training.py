"""Policy supervision, branch feedback and evaluation must stay separate."""

from pathlib import Path

import numpy as np
import pytest

from mario_rl.outcomes import Result
from smb3.game import BUTTONS
from smb3.scenarios import CHECK
from smb3.scenarios import HELD_OUT
from smb3.scenarios import SHIFT
from smb3.scenarios import TRAIN_DELAYS
from smb3.targets import Branches
from smb3.targets import Experts
from smb3.traces import SAMPLE
from smb3.traces import Trace


def test_a_training_delay_was_counted_as_an_unseen_start() -> None:
    seen = set(CHECK) | set(TRAIN_DELAYS)
    assert seen.isdisjoint(HELD_OUT)
    assert min(SHIFT) > max(seen)


def test_continuation_rejects_mixed_actors_before_loading_replay(tmp_path: Path) -> None:
    import hashlib
    import json

    import torch

    from smb3.policy import Network
    from smb3.pretrain import prior

    model = tmp_path / "policy.pt"
    torch.save(Network().state_dict(), model)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    manifest = tmp_path / "summary.json"
    plans = [{"actor_sha256": digest}]
    manifest.write_text(json.dumps({"plans": plans + [{"actor_sha256": "stale"}]}))
    with pytest.raises(ValueError, match="different actor"):
        prior(tmp_path, model, tmp_path)
    manifest.write_text(json.dumps({"plans": plans}))
    saved = Experts.merge(None, [(dict(course="a", delay=0, campaign=True), samples(1, 2))])
    saved.save(tmp_path)
    assert prior(tmp_path, model, tmp_path).steps.tobytes() == saved.steps.tobytes()


def test_failed_branches_are_balanced_by_visit_even_when_their_lengths_differ() -> None:
    trace = Trace()
    for i, outcome in enumerate([Result.CUTOFF, Result.DEATH, Result.DEATH, Result.STALL, Result.WIN]):
        edge = trace.edge(-1, bytes((i + 1) * SAMPLE.itemsize))
        trace.visit(edge, outcome, -1.0 if outcome == Result.DEATH else 0.5)
    branches = Branches.combine([Branches.from_archive(trace.archive(b""))])
    assert branches.counts[Result.DEATH] == 2
    assert len(branches.step) == 15
    for result in Result:
        assert branches.weight[branches.outcome == result].sum() == pytest.approx(15 / len(Result))
    assert branches.weight[1:3].sum() == pytest.approx(branches.weight[3:6].sum())


def samples(*keys: int) -> np.ndarray:
    data = np.zeros(len(keys), dtype=SAMPLE)
    data["state"][:, 0] = keys
    data["pad"] = BUTTONS[0]
    return data


def test_rehearsal_preserves_the_campaign_and_new_recoveries_across_rounds(tmp_path: Path) -> None:
    a = dict(course="a", delay=0)
    b = dict(course="b", delay=2)
    fixed = Experts.merge(None, [(a, samples(2, 3)), (dict(a, campaign=True), samples(1, 2)), (b, samples(4))])
    fixed.save(tmp_path)
    newer = samples(1, 5)
    newer["pad"] = BUTTONS[1]
    result = Experts.merge(Experts.load(tmp_path), [(a, newer), (dict(b, delay=4), samples(6))])
    assert result.steps["state"][:, 0].tolist() == [1, 2, 4, 6, 3, 5]
    assert result.steps["pad"].tolist() == [BUTTONS[0]] * 5 + [BUTTONS[1]]
    assert result.campaign == 2
    assert result.rehearsal == 4


def test_action_conditioned_feedback_updates_only_the_action_taken_and_refits_without_moving_the_policy() -> None:
    import torch

    from smb3.learn import Feedback
    from smb3.learn import refit_feedback
    from smb3.policy import Network

    torch.manual_seed(7)
    observations = samples(0, 0)
    observations["pad"] = BUTTONS[1]
    observations["frames"] = 4
    trace = Trace()
    trace.visit(trace.edge(-1, observations.tobytes()), Result.DEATH, -1.0)
    data = Branches.combine([Branches.from_archive(trace.archive(b""))])
    feedback = Feedback.load(data, torch.device("cpu"))
    net = Network()
    before = net(feedback.x)
    loss = feedback.loss(net, torch.arange(2))
    loss.backward()
    gradient = net.outcome.bias.grad.view(len(BUTTONS), len(Result))
    assert gradient[1, Result.DEATH] < 0
    assert gradient[1, Result.CUTOFF] > 0
    assert torch.count_nonzero(gradient[[0, *range(2, len(BUTTONS))]]) == 0
    refit_feedback(net, feedback, torch.Generator().manual_seed(7))
    after = net(feedback.x)
    torch.testing.assert_close(after[0], before[0], rtol=0, atol=0)
    assert (after[1] < before[1]).all()
    assert (after[2][:, 1, Result.DEATH] > before[2][:, 1, Result.DEATH]).all()


def test_selection_cannot_choose_an_incomplete_campaign_or_see_blind_results() -> None:
    from smb3.history import rank

    continuous = dict(campaign=dict(completed=True), practice=dict(wins=37, reward=0.8))
    broken = dict(campaign=dict(completed=False), practice=dict(wins=42, reward=0.9))
    assert rank(continuous) > rank(broken)
    assert rank(dict(continuous, held_out=dict(wins=0))) == rank(dict(continuous, held_out=dict(wins=90)))


def test_a_recovery_cannot_displace_a_later_uninterrupted_win_from_the_same_start() -> None:
    base = dict(course="a", delay=0)
    alternate = dict(course="a", delay=6)
    rescue = samples(2, 3, 4)
    rescue["pad"] = BUTTONS[1]
    fixed = Experts.merge(
        None, [(dict(base, campaign=True), samples(1)), (dict(alternate, changed=True, mistake=1), rescue)]
    )
    assert ("a", 6) not in fixed.covered
    result = Experts.merge(fixed, [(alternate, samples(2, 5))])
    assert result.steps["state"][: result.rehearsal, 0].tolist() == [1, 2, 5, 3, 4]
    assert result.steps["pad"][: result.rehearsal].tolist() == [BUTTONS[0]] * 3 + [BUTTONS[1]] * 2


def test_recovery_rehearsal_keeps_only_the_immediate_response_but_trains_the_full_verified_route(
    tmp_path: Path,
) -> None:
    from smb3.moves import CHUNK
    from smb3.search import DEPTH

    count = CHUNK * DEPTH
    success = dict(course="course", delay=0, campaign=True)
    recovery = dict(course="course", delay=0, changed=True, mistake=2)
    result = Experts.merge(None, [(success, samples(1)), (recovery, samples(*range(2, count + 7)))])
    result.save(tmp_path)
    replayed = Experts.load(tmp_path)
    assert replayed.campaign == replayed.routes == 1
    assert replayed.rehearsal == 1 + count
    assert replayed.steps["state"][1 : replayed.rehearsal, 0].tolist() == list(range(4, count + 4))
    assert sorted(replayed.steps["state"][:, 0]) == list(range(1, count + 7))


def test_independent_courses_have_priority_examples_without_claiming_a_campaign_clear() -> None:
    first = dict(course="first", delay=0, primary=True)
    second = dict(course="second", delay=0, primary=True)
    extra = dict(course="first", delay=2)
    result = Experts.merge(None, [(extra, samples(2)), (first, samples(1)), (second, samples(3))])
    assert result.campaign == 2 and result.routes == 3
    assert result.steps["state"][:, 0].tolist() == [1, 3, 2]


def test_independent_checkpoint_selection_never_needs_or_implies_a_campaign_result() -> None:
    from smb3.history import rank

    result = dict(practice=dict(wins=42, reward=0.1))
    assert rank(result) == (False, 42, 0.1)
    assert rank(dict(result, held_out=dict(wins=70))) == rank(result)
