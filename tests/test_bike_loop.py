"""Excitebike planning, clean firsts and self-play frame accounting."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pytest

from excitebike import evaluate
from excitebike import game
from excitebike import riding
from excitebike import value_search
from excitebike.branches import Outcome
from excitebike.collect import assignment
from excitebike.demonstrate import verify
from excitebike.game import Game
from excitebike.game import Race
from excitebike.game import buttons
from excitebike.game import next_race
from excitebike.game import rom_path
from excitebike.game import start
from excitebike.targets import labels
from excitebike.targets import samples
from excitebike.value_search import Ledger
from excitebike.value_search import actor
from excitebike.value_search import decide

data = pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires recorded races")


@pytest.mark.parametrize(("rank", "clean", "reward"), [(1, True, 1.25), (1, False, 1), (2, True, 0), (None, True, 0)])
def test_no_clean_bonus_for_a_runner_up_or_unfinished_race(rank: int | None, clean: bool, reward: float) -> None:
    assert game.finish_reward(rank, clean) == reward


@data
@pytest.mark.parametrize(("track", "drops"), [(1, 4), (2, 0)])
def test_a_mud_hit_counts_even_when_the_rider_stays_upright_but_jumps_are_clean(track: int, drops: int) -> None:
    path = Path(os.environ["EXCITEBIKE_DATA"]) / "demos" / f"A{track}-0-challenge.npz"
    env = start("A", track, render=True)
    race = Race(env, render=True)
    with np.load(path) as demo:
        for action in demo["actions"].tolist():
            race.play(buttons(tuple(action)))
    result = race.result()
    assert result.won and not result.crashes and not result.overheats
    assert race.slowdowns == drops
    assert race.clean == (drops == 0)
    assert result == verify(start("A", track), path, render=False)


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ROUND"), reason="requires MCTS traces")
def test_a_tied_line_revisited_later_was_reported_as_a_value_driven_move_change() -> None:
    folder = Path(os.environ["EXCITEBIKE_ROUND"])
    for path in sorted((folder / "demos").glob("*.npz"))[:64]:
        with np.load(path) as demo, np.load(folder / "branches" / path.name) as branches:
            trace, choices, outcomes = demo["trace"], demo["recommended"], branches["outcomes"]
            raw = np.where(outcomes == 0, trace["score"], trace["utility"])
            actions = trace["inputs"][:, :, 0, 1]
            best = raw.max(1, keepdims=True)
            selected = np.where(actions == choices[:, None], raw, -np.inf).max(1)
            tied = (selected >= best[:, 0] - 1e-4) & (actions[np.arange(len(choices)), raw.argmax(1)] != choices)
            if tied.any():
                changed = value_search.value_reversals(trace, outcomes, choices)
                assert not changed[tied].any()
                assert np.all(selected[changed] + 1e-4 < best[changed, 0])
                return
    pytest.fail("No tie observed in the search traces")


learned = pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires policy and prediction checkpoints")


def test_no_held_out_delay_or_mistake_position_used_for_exploration() -> None:
    excluded = evaluate.HELD_OUT + evaluate.LARGE_SHIFTS + evaluate.CONFIRM_DELAYS + evaluate.CONFIRM_SHIFTS
    assert set(riding.DELAYS).isdisjoint(excluded + riding.DEV_DELAYS)
    assert set(riding.TILTS).isdisjoint(evaluate.MISTAKES + evaluate.CONFIRM_MISTAKES + riding.DEV_TILTS)
    assert all(assignment(10001, i, 0)[2] in riding.DELAYS for i in range(32))


@learned
def test_the_value_estimate_reverses_real_choices_without_advancing_the_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = actor(Path(os.environ["EXCITEBIKE_ACTOR"]))
    game_env = start("B", 3, 10)
    race = Race(game_env)
    reference = Race(start("B", 3, 10, True), render=True)
    sim = Game(rom_path())
    on, off = Ledger(), Ledger()
    for i in range(60):
        before = race.ram.copy()
        saved = game_env.save_state().copy()
        choice, _ = decide(game_env, sim, model, random.Random(i), on, i, clean=race.clean, explore=False)
        with monkeypatch.context() as patch:
            patch.setattr(value_search, "VALUE_SCALE", 0.0)
            baseline, _ = decide(game_env, sim, model, random.Random(i), off, i, clean=race.clean, explore=False)
        np.testing.assert_array_equal(game_env.save_state(), saved)
        np.testing.assert_array_equal(race.ram, before)
        race.play(buttons(choice))
        reference.play(buttons(choice))
        np.testing.assert_array_equal(race.ram, reference.ram)
        if choice != baseline:
            assert np.any(on.trace[i]["value"] != 0)
            return
    pytest.fail("No steering choice affected by the value head")


@data
@learned
@pytest.mark.parametrize(
    ("mode", "track", "delay", "leg", "outcome", "target"),
    [
        ("A", 2, 0, "challenge", Outcome.FIRST, 1.25),
        ("A", 1, 0, "challenge", Outcome.FIRST, 1.0),
        ("B", 5, 20, "final", Outcome.LOWER, -1.0),
    ],
)
def test_a_terminal_branch_uses_its_own_rank_and_the_clean_history(
    mode: str, track: int, delay: int, leg: str, outcome: Outcome, target: float
) -> None:
    demos = Path(os.environ["EXCITEBIKE_DATA"]) / "demos"
    live = start(mode, track, delay)
    name = f"{mode}{track}-{delay}"
    if leg == "final":
        assert verify(live, demos / f"{name}-challenge.npz", render=False).advances
        next_race(live, track)
    race = Race(live)
    with np.load(demos / f"{name}-{leg}.npz") as d:
        for action in d["actions"][:-1].tolist():
            race.play(buttons(tuple(action)))
    ledger = Ledger()
    decide(
        live,
        Game(rom_path()),
        actor(Path(os.environ["EXCITEBIKE_ACTOR"])),
        random.Random(1),
        ledger,
        0,
        clean=race.clean,
    )
    outcomes = ledger.outcomes[:1]
    trace = ledger.trace[:1]
    actual, values, _ = labels(ledger.indices[:1], trace, outcomes, ledger.values[:1], 0)
    assert (outcomes == outcome).any()
    assert (trace["value"][outcomes != Outcome.CUTOFF] == 0).all()
    assert (values[actual[:, -1] == outcome] == target).all()
    if outcome == Outcome.FIRST:
        np.testing.assert_allclose((trace["utility"] - trace["score"])[outcomes == outcome], 80 * target, atol=1e-4)


@learned
def test_partial_race_spends_exact_live_frames_and_still_preserves_all_visits(tmp_path: Path) -> None:
    for group in ("demos", "branches"):
        (tmp_path / group).mkdir()
    (result,) = riding.episode(Path(os.environ["EXCITEBIKE_ACTOR"]), tmp_path, 1, "B", 4, 10, 918, 195)
    assert result["cutoff"] and result["rank"] is None and result["reward"] == 0
    assert result["frames"] == 195 and result["roots"] == 13
    with np.load(tmp_path / "branches" / result["file"]) as b:
        assert b["indices"].shape[:2] == (13, 16)
        assert np.count_nonzero(b["indices"] >= 0) == result["decisions"]


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ROUND"), reason="requires self-play races")
def test_first_place_cloning_excludes_exploration_and_failures_but_keeps_all_outcomes() -> None:
    folder = Path(os.environ["EXCITEBIKE_ROUND"])
    files = []
    expected = []
    observed = set()
    decisions = 0
    for path in sorted((folder / "demos").glob("*.npz")):
        with np.load(path) as d:
            reward = float(d["reward"])
            if reward in observed or not d["explored"].any() or not d["forced"].any():
                continue
            observed.add(reward)
            if reward:
                keep = ~d["explored"] & ~d["forced"]
                expected.extend([reward] * int(keep.sum()))
            decisions += np.count_nonzero(d["trace"]["inputs"][..., 0])
            files.append(path)
            if len(observed) == 3:
                break
    assert observed == {0, 1.0, 1.25}
    training = samples(files, "cpu", recovery=True)
    assert training.expert_weights.tolist() == expected
    assert len(training.expert) == len(expected)
    assert len(training.branches) == decisions
    classes = training.branches[:, -1].unique()
    for label in classes:
        mass = training.weights[training.branches[:, -1] == label].sum()
        assert float(mass) == pytest.approx(decisions / len(classes), rel=1e-5)


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_INITIAL"), reason="requires original validation")
@data
def test_flat_campaign_validation_must_recover_all_28_standard_training_races() -> None:
    from excitebike.starts import examples
    from excitebike.starts import initial

    source = Path(os.environ["EXCITEBIKE_DATA"])
    metrics = Path(os.environ["EXCITEBIKE_INITIAL"])
    routes = initial(source, metrics)
    assert sum(len(route["files"]) for route in routes.values()) == 28
    assert all(len(routes[f"{m}1"]["files"]) == 6 for m in "AB")
    batch = examples(source, metrics.parent, routes)
    assert batch is not None
    assert batch[0].shape[0] == batch[2].shape[0]


@learned
def test_previous_validation_frames_were_charged_to_the_next_collection(tmp_path: Path) -> None:
    from excitebike.collect import collect
    from mario_rl.runtime import Run

    run = Run(tmp_path, 2, rom_path)
    try:
        start("A", 2, render=True)
        before = int(run.meter[0])
        assert before > 0
        out = tmp_path / "round-02"
        result = collect(run, Path(os.environ["EXCITEBIKE_ACTOR"]), out, 1007, 10002, rehearse=True)
        progress = json.loads((out / "progress.json").read_text())
        assert result["frames"] == 1007
        assert result["cutoff"] == 32 and result["completed"] == 0
        assert progress["native_frames"] == int(run.meter[0]) - before > result["frames"]
        calls = int(run.meter[0])
        assert collect(run, Path(os.environ["EXCITEBIKE_ACTOR"]), out, 1007, 10002, rehearse=True) == result
        assert int(run.meter[0]) == calls
    finally:
        run.close()


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_REHEARSAL"), reason="requires standard self-play from round two")
@data
def test_conflicting_turns_at_decision_twelve_discarded_a_campaign_with_four_clean_firsts() -> None:
    from excitebike.starts import examples
    from excitebike.starts import initial
    from excitebike.starts import route

    source = Path(os.environ["EXCITEBIKE_DATA"])
    rehearsal = Path(os.environ["EXCITEBIKE_REHEARSAL"])
    routes = initial(source, rehearsal.parent / "start")
    rows = json.loads((rehearsal / "episodes" / "000000.json").read_text())
    assert len(rows) == 6 and all(r["first"] and not r["explored"] and not r["forced"] for r in rows)
    routes["A1"] = route(rehearsal.name, rows)
    assert examples(source, rehearsal.parent, routes) is not None


@data
@learned
def test_the_new_course_embedding_starts_with_exactly_the_recovered_scores_and_survives_reload(tmp_path: Path) -> None:
    import torch

    from excitebike.policy import load

    model = load(Path(os.environ["EXCITEBIKE_ACTOR"]) / "policy.pt")
    obs = []
    for track in range(1, 6):
        with np.load(Path(os.environ["EXCITEBIKE_DATA"]) / "demos" / f"A{track}-0-challenge.npz") as demo:
            obs.append(demo["ram"][12])
    ram = np.stack(obs)
    original = model(*model.inputs(ram))
    model.enable_course()
    x, tiles = model.inputs(ram)
    assert x[:, -1].tolist() == [0, 1, 2, 3, 4]
    torch.testing.assert_close(original, model(x, tiles), rtol=0, atol=0)
    with torch.no_grad():
        model.course.weight[0].add_(1)
    expected = model(x, tiles)
    assert not torch.equal(expected[1][0], original[1][0])
    torch.testing.assert_close(expected[1][1:], original[1][1:])
    path = tmp_path / "policy.pt"
    torch.save(model.state_dict(), path)
    reloaded = load(path)
    torch.testing.assert_close(reloaded(*reloaded.inputs(ram)), expected, rtol=0, atol=0)


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_REHEARSED_POLICY"), reason="requires clean campaign model")
def test_perfect_cuda_accuracy_was_reported_as_099999994() -> None:

    from excitebike.improve import preserve_starts
    from excitebike.policy import load
    from excitebike.starts import examples

    root = Path(os.environ["EXCITEBIKE_REHEARSAL"])
    bank = json.loads((root / "routes.json").read_text())
    inputs = examples(Path(os.environ["EXCITEBIKE_DATA"]), root.parent, bank)
    net = load(Path(os.environ["EXCITEBIKE_REHEARSED_POLICY"])).cuda()
    steps, accuracy = preserve_starts(net, tuple(x.to("cuda") for x in inputs))
    assert steps == 0 and accuracy == 1.0
