"""Excitebike finish, restore and trajectory coverage checks."""

import os
import random
from dataclasses import replace
from pathlib import Path

import mario_single_env as native
import numpy as np
import pytest
import torch

from excitebike import evaluate
from excitebike import train
from excitebike.branches import Outcome
from excitebike.branches import replay
from excitebike.evaluate import play
from excitebike.evaluate import summary
from excitebike.game import COURSES
from excitebike.game import Race
from excitebike.game import buttons
from excitebike.game import next_race
from excitebike.game import start
from excitebike.learn import avoidance_loss
from excitebike.learn import batches
from excitebike.policy import Policy
from excitebike.policy import load
from excitebike.policy import observe
from excitebike.policy import traffic
from excitebike.search import search
from excitebike.targets import samples

rom = pytest.mark.skipif(not os.environ.get("EXCITEBIKE_ROM"), reason="Set EXCITEBIKE_ROM for real races")


@rom
def test_solo_and_rival_races_aliased_when_opponents_left_the_nearby_window() -> None:
    solo, rivals = Race(start("A", 4)), Race(start("B", 4))
    for race in (solo, rivals):
        for _ in range(7):
            race.play(buttons((2, 0)))
    assert any(not torch.equal(x, y) for x, y in zip(observe(solo.ram), observe(rivals.ram), strict=True))


@rom
def test_third_place_advances_but_cannot_win_both_races() -> None:
    rows = play(None, "A", 1, 0)
    assert [(r["time_cs"], r["rank"]) for r in rows] == [(7286, 1), (8945, 3)]
    result = summary(rows)
    assert result["challenges"] == 1 and result["finals_reached"] == 1
    assert result["finals"] == result["pairs"] == 0


@rom
def test_search_rolls_back_even_the_frame_phase_before_applying_the_action() -> None:
    env = start("B", 4)
    other = start("B", 4)
    a, b = Race(env), Race(other, True)
    for _ in range(6):
        a.play(buttons((2, 0)))
        b.play(buttons((2, 0)))
    action, branches = search(env, random.Random(42))
    assert any(branch.depth > 1 for branch in branches)
    assert len({branch.path[0] for branch in branches}) > 1
    np.testing.assert_array_equal(a.ram, b.ram)
    for _ in range(12):
        a.play(buttons(action))
        b.play(buttons(action))
        np.testing.assert_array_equal(a.ram, b.ram)


def test_uneven_batches_do_not_drop_the_last_rollout_input() -> None:
    result = list(batches(119, 17, 4, torch.device("cpu"), 27))
    assert len(result) == 17
    assert torch.bincount(torch.cat(result)).tolist() == [4] * 119


@rom
@pytest.mark.skipif(not os.getenv("EXCITEBIKE_POLICY"), reason="requires a complete policy")
@pytest.mark.parametrize(("mode", "track"), COURSES)
def test_conflicting_shifted_actions_previously_cost_firsts_at_the_standard_start(mode: str, track: int) -> None:
    rows = play(Path(os.environ["EXCITEBIKE_POLICY"]), mode, track, 0)
    assert [r["rank"] for r in rows] == [1, 1]


@rom
@pytest.mark.skipif(not os.getenv("EXCITEBIKE_POLICY"), reason="requires a complete policy")
def test_after_winning_track_one_the_next_final_was_missed() -> None:
    rows = play(Path(os.environ["EXCITEBIKE_POLICY"]), "A", 1, 0, campaign=True)
    assert [(r["track"], r["race"]) for r in rows[:3]] == [(1, "challenge"), (1, "final"), (2, "final")]


@rom
@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires the saved MCTS demonstrations")
def test_branch_results_changed_the_rivals_at_the_next_start(tmp_path: Path) -> None:
    demos = Path(os.environ["EXCITEBIKE_DATA"]) / "demos"
    env = start("B", 5, 20)
    replay(env, demos / "B5-20-challenge.npz", tmp_path / "branches.npz")
    next_race(env, 5)
    with np.load(demos / "B5-20-final.npz") as final:
        np.testing.assert_array_equal(env.ram_buffer(), final["ram"][0])


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires the saved MCTS demonstrations")
def test_second_place_teaches_outcomes_but_never_supplies_actions_to_clone() -> None:
    demos = Path(os.environ["EXCITEBIKE_DATA"]) / "demos"
    paths = [demos / f"B5-20-{name}.npz" for name in ("challenge", "final")]
    data = samples(paths, "cpu")
    counts = []
    with np.load(paths[0]) as demo:
        assert int(demo["rank"]) == 1
        assert torch.equal(data.expert[:, 1:], torch.from_numpy(demo["actions"]))
    with np.load(paths[1]) as demo:
        assert int(demo["rank"]) == 2
    for path in paths:
        with np.load(path) as demo:
            counts.append(np.count_nonzero(demo["trace"]["inputs"][:, :, :, 0]))
    assert len(data.branches) == sum(counts)
    outcome = data.branches[:, -1]
    assert (data.values[outcome == Outcome.LOWER] == -1).all()
    assert (data.values[outcome == Outcome.FIRST] == 1).all()
    assert (data.weights > 0).all()
    for label in (Outcome.CUTOFF, Outcome.CRASH, Outcome.FIRST, Outcome.LOWER):
        assert float(data.weights[outcome == label].sum()) == pytest.approx(sum(counts) / 4, rel=1e-5)


@rom
@pytest.mark.skipif(not os.getenv("EXCITEBIKE_POLICY"), reason="requires a complete policy")
def test_greedy_recovery_steps_no_hidden_frames() -> None:
    counter = np.zeros(4, np.uint64)
    native.measure(counter)
    try:
        rows = play(Path(os.environ["EXCITEBIKE_POLICY"]), "B", 3, 0, mistake=24)
        assert [row["changed"] for row in rows].count(True) == 1
        assert counter[0] == counter[1] > sum(row["frames"] for row in rows)
    finally:
        native.measure(np.zeros(4, np.uint64))


@rom
@pytest.mark.parametrize("contact", [True, False])
def test_reloading_the_imitation_control_did_not_keep_the_risk_penalty_off(tmp_path: Path, contact: bool) -> None:
    game = start("B", 2)
    inputs = observe(game.ram_buffer())
    model = Policy(contact=contact)
    model.penalty = torch.tensor(0.0)
    checkpoint = tmp_path / "control.pt"
    torch.save(model.state_dict(), checkpoint)
    torch.testing.assert_close(load(checkpoint)(*inputs)[1], model(*inputs)[1])


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires practice races")
def test_forced_tilts_supply_no_imitation_labels_but_keep_every_search_decision() -> None:
    root = Path(os.environ["EXCITEBIKE_DATA"])
    file = root / "demos" / "A1-42-challenge.npz"
    data = samples([file], "cpu")
    with np.load(file) as race, np.load(root / "branches" / file.name) as replay:
        forced, trace, indices = race["forced"], race["trace"], replay["indices"]
        assert int(race["rank"]) == 1 and forced.sum() == 3
        labels = np.column_stack((indices[:, 0, 0], race["actions"]))
        np.testing.assert_array_equal(data.expert, labels[~forced])
        # Preserve repeats and their outcomes even when multiple visits shared exactly the same RAM.
        keep = trace["inputs"][..., 0] != 0
        np.testing.assert_array_equal(data.branches[:, 0], indices[keep])
        np.testing.assert_array_equal(data.branches[:, 1:3], trace["inputs"][keep])
        np.testing.assert_array_equal(data.branches[:, -1], replay["outcomes"][np.nonzero(keep)[:2]])


@rom
@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires saved MCTS visits")
def test_reused_prefixes_hid_conflicting_scores_on_repeat_visits(tmp_path: Path) -> None:
    source = Path(os.environ["EXCITEBIKE_DATA"]) / "demos" / "A1-42-challenge.npz"
    with np.load(source) as original:
        data = dict(original)
    visits = data["trace"][0]
    paths = [record["inputs"].tobytes() for record in visits]
    repeated = next(i for i, path in enumerate(paths) if path in paths[:i])
    visits["score"][repeated] += 1
    damaged = tmp_path / source.name
    np.savez(damaged, **data)
    with pytest.raises(RuntimeError, match="Different rollout"):
        replay(start("A", 1, 42), damaged, tmp_path / "out.npz")


@rom
def test_crash_risk_changed_when_the_same_rivals_were_listed_in_a_different_order() -> None:
    game = start("B", 3)
    ram = game.ram_buffer()
    x, _ = observe(ram)
    rivals = torch.from_numpy(traffic(ram.reshape(1, -1))).view(1, 3, -1)
    assert rivals[0, :, 0].all()
    permuted = x.clone()
    permuted[:, -rivals.numel() :] = rivals.flip(1).flatten(1)
    model = Policy()
    torch.testing.assert_close(model.hazard(x), model.hazard(permuted))


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires saved losing and winning races")
def test_a_second_place_race_can_teach_which_steering_choices_to_avoid() -> None:
    root = Path(os.environ["EXCITEBIKE_DATA"])
    first, second = [root / "demos" / f"B5-20-{leg}.npz" for leg in ("challenge", "final")]
    data = samples([first, second], "cpu", recovery=True)
    with (
        np.load(root / "branches" / first.name) as a,
        np.load(root / "branches" / second.name) as b,
        np.load(second) as d,
    ):
        assert int(d["rank"]) == 2
        n = len(a["states"])
        roots = b["indices"][:, 0, 0] + n
        neutral = d["trace"][:, :9]
        crash = (neutral["end"] == 1) & (neutral["inputs"][:, :, 2, 0] == 0)
        valid = crash.any(1) & ~crash.all(1)
        assert valid.any() and (~valid).any()
        expected = np.column_stack((roots[valid], crash[valid]))
        np.testing.assert_array_equal(data.alternatives[data.alternatives[:, 0] >= n], expected)
        assert (data.expert[:, 0] < n).all()


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires a second-place finish")
def test_a_gradient_step_on_a_losing_race_reduces_the_probability_of_unsafe_moves() -> None:
    root = Path(os.environ["EXCITEBIKE_DATA"])
    first, second = [root / "demos" / f"B5-20-{leg}.npz" for leg in ("challenge", "final")]
    data = samples([first, second], "cpu", recovery=True)
    with np.load(root / "branches" / first.name) as a:
        pair = data.alternatives[data.alternatives[:, 0] >= len(a["states"])][:1]
    obs, unsafe = pair[:, 0], pair[0, 1:].bool()
    model = Policy()
    optimizer = torch.optim.SGD([model.steer.bias], lr=0.1)

    @torch.no_grad()
    def mass() -> float:
        _, score = model(data.x[obs], data.tiles[obs].long())
        return float(score.softmax(1)[0, unsafe].sum())

    before = mass()
    avoidance_loss(model, replace(data, alternatives=pair), torch.Generator()).backward()
    optimizer.step()
    assert mass() < before


@pytest.mark.skipif(
    not (os.getenv("EXCITEBIKE_DATA") and os.getenv("EXCITEBIKE_SELFPLAY")), reason="requires a student recovery run"
)
def test_a_student_first_still_contributes_only_search_targets() -> None:
    folder = Path(os.environ["EXCITEBIKE_SELFPLAY"])
    first = Path(os.environ["EXCITEBIKE_DATA"]) / "demos" / "B5-20-challenge.npz"
    for student in sorted((folder / "demos").glob("*.npz")):
        with np.load(student) as race:
            if int(race["rank"]) == 1:
                assert race["forced"].sum() == 3
                assert int(race["selected"].sum()) == len(race["trace"]) < len(race["ram"])
                extra = int(np.count_nonzero(race["trace"]["inputs"][..., 0]))
                break
    else:
        pytest.fail("No firsts in the student data")
    teacher = samples([first], "cpu")
    mixed = samples([first, student], "cpu", recovery=True)
    assert len(mixed.branches) == len(teacher.branches) + extra
    assert torch.equal(mixed.expert[:, 1:], teacher.expert[:, 1:])


def test_the_confirmation_set_has_400_cases_outside_the_first_timing_sweep() -> None:
    delays = set(evaluate.CONFIRM_DELAYS + evaluate.CONFIRM_SHIFTS)
    training = train.DELAYS + train.PRACTICE + train.VALIDATION
    assert len(delays) == 20 and delays.isdisjoint(training + evaluate.HELD_OUT + evaluate.LARGE_SHIFTS)
    changed = set(evaluate.CONFIRM_MISTAKES)
    assert len(changed) == 10 and changed.isdisjoint(evaluate.MISTAKES)
    assert len(COURSES) * (len(delays) + 2 * len(changed)) == 400
