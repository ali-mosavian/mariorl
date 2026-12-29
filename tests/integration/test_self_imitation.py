"""Regression cases for collecting successful experience in FCEUmm."""

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import enter_level
from mario_rl.environment.fceumm import power_on
from mario_rl.environment.fceumm import start
from mario_rl.models.level_policy import network
from scripts.evaluate_levels import campaign
from scripts.evaluate_levels import confirm_finish
from scripts.evaluate_levels import play_batch
from scripts.explore_levels import main
from scripts.explore_levels import search
from scripts.train_self_imitation import samples

pytest.importorskip("mario_single_env")


def test_underwater_starts_at_different_heights_left_the_archive_empty() -> None:
    result = search((2, 2), budget=1, seed=2, delays=[0, 32], pipes=False)
    assert result["decisions"] == 2
    assert result["frontier"]


@pytest.mark.parametrize("budget", [42, 60])
def test_short_branches_rewound_2_2_mid_pipe_before_control_returned(tmp_path: Path, budget: int) -> None:
    # This swim ends at x=3010. The exit takes 42 decisions, the first branch allowed only 35.
    buttons = (Path(__file__).parents[1] / "fixtures/pipe-2-2.txt").read_text().strip()
    resume = tmp_path / "2-2.json"
    resume.write_text(json.dumps({"level": [2, 2], "delay": 32, "prefixes": {"0x1": list(map(int, buttons))}}))
    result = search((2, 2), budget=budget, seed=4, delays=[32], resume=resume)
    assert result["decisions"] <= len(buttons) + budget
    assert "0x25" in result["frontier"]


def test_warming_8_2_from_a_dead_end_erased_the_only_chance_to_jump(tmp_path: Path) -> None:
    (tmp_path / "8-2.json").write_text(json.dumps({"actions": [3, 3, 3, 3]}))
    result = search((8, 2), budget=220, seed=28, delays=[308], prior=tmp_path)
    assert result["frontier"]["0x32"] > 80


def test_farthest_checkpoint_in_7_2_died_on_every_action_three_frames_later() -> None:
    from mario_rl.environment.fceumm import BUTTONS
    from scripts.explore_levels import Archive
    from scripts.explore_levels import Starts

    starts = Starts((7, 2), [0])
    env = starts.envs[0]
    archive = Archive()
    rng = random.Random(16910)
    prefix = bytearray()
    actions = (Path(__file__).parents[1] / "fixtures/fall-7-2.txt").read_text().strip()
    for action in map(int, actions):
        prefix.append(action)
        assert not starts.advance(action)
        archive.add(starts, env.ram_buffer(), prefix, rng)
    assert env.x_pos == 2638
    state = env.save_state()
    for a in range(len(BUTTONS)):
        env.load_state(state)
        assert advance(env, a) and env.is_dying
    best = max(archive.frontier.values(), key=lambda c: c.x)
    assert best.x > 2400
    for a in range(len(BUTTONS)):
        starts.restore(best)
        if not advance(env, a):
            break
    else:
        pytest.fail("Every branch from the saved frontier dies within one decision")


def test_long_delay_started_play_after_death_and_counted_a_second_life() -> None:
    level = (1, 2)
    model = network(16, "cpu").eval()
    # A Goomba reaches the idle player on frame 318 of 1-2.
    (row,) = play_batch(model, [start(level)], level, (520,), False)
    assert not row["clear"] and row["decisions"] == 0 and row["life"] == 2
    with pytest.raises(ValueError, match="before control"):
        search(level, budget=10, seed=2, delays=[520])


def test_cpu_observations_could_not_drive_a_cuda_policy() -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("Needs CUDA")
    level = (1, 1)
    model = network(16, "cuda").eval()
    with torch.no_grad():
        model.head.advantage_stream[-1].weight.zero_()
        model.head.advantage_stream[-1].bias[3] = 1
    results = play_batch(model, [start(level), start(level)], level, (0, 26), False)
    assert [r["x"] for r in results] == [315, 315]
    assert all(not r["clear"] for r in results)


def test_campaign_repeats_count_only_lives_that_reached_each_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from scripts import evaluate_levels as evaluation

    # One recorded first-stage win and one run into the first Goomba. Only the winner can attempt 1-2.
    trace = (Path(__file__).parents[1] / "fixtures/power-1-1.txt").read_text().strip()
    controls = iter(map(int, trace))
    model = network(16, "cpu").eval()

    def scores(obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return torch.eye(8)[[next(controls, 3)] + [3] * (len(obs) - 1)]

    output = tmp_path / "campaign.json"
    monkeypatch.setattr(model, "forward", scores)
    monkeypatch.setattr(evaluation, "load_policy", lambda *args: model)
    args = ["evaluate", "unused.pt", "--campaign", "--delays", "4", "0", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args)
    evaluation.main()
    rows = json.loads(output.read_text())
    assert [(row["campaign_delay"], row["level"], row["delay"], row["clear"]) for row in rows] == [
        (4, [1, 1], 4, True),
        (0, [1, 1], 0, False),
        (4, [1, 2], 0, False),
    ]
    assert output.with_suffix(".levels.csv").read_text().splitlines()[1:] == ["1-1,1,2,50.00,1", "1-2,0,1,0.00,0"]


def _timed_game(
    checkpoint: Path, render: bool, device: str, delays: tuple[int, ...], title_wait: int = 0
) -> list[dict]:
    return [dict(row, pid=os.getpid()) for row in campaign(checkpoint, render, device, delays, title_wait=title_wait)]


def test_campaign_batches_ignored_workers_and_ran_every_game_on_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from scripts import evaluate_levels as evaluation

    model = network(16, "cpu")
    with torch.no_grad():
        head = model.head.advantage_stream[-1]
        head.weight.zero_()
        head.bias.zero_()
        head.bias[3] = 1
    checkpoint = tmp_path / "run.pt"
    torch.save({"model": model.state_dict(), "width": 16}, checkpoint)
    output = tmp_path / "games.json"
    args = ["evaluate", str(checkpoint), "--campaign", "--delays", "6", "0", "4", "--batch-size", "2", "--workers", "2"]
    monkeypatch.setattr(evaluation, "campaign", _timed_game)
    monkeypatch.setattr(sys, "argv", [*args, "--title-wait", "36", "--output", str(output)])
    evaluation.main()
    rows = json.loads(output.read_text())
    assert [r["campaign_delay"] for r in rows] == [6, 0, 4]
    assert all(r["title_wait"] == 36 and r["entry_frames"] == 245 for r in rows)
    assert all(r["pid"] != os.getpid() for r in rows)
    assert output.with_suffix(".levels.csv").read_text().splitlines()[1:] == ["1-1,0,3,0.00,0"]


@pytest.mark.parametrize("title_wait", [0, 36])
def test_search_could_only_collect_a_campaign_at_the_original_start(
    title_wait: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import explore_levels as exploration

    monkeypatch.setattr(exploration, "LEVELS", ((1, 1),))
    actions = list(map(int, (Path(__file__).parents[1] / "fixtures/power-1-1.txt").read_text().strip()))
    (tmp_path / "1-1.json").write_text(json.dumps({"actions": actions}))
    output = tmp_path / "later"
    args = [
        "explore",
        "--campaign",
        "--delays",
        "128",
        "--budget",
        "1",
        "--output",
        str(output),
        "--prior",
        str(tmp_path),
    ]
    if title_wait:
        args.extend(["--title-wait", str(title_wait)])
    monkeypatch.setattr(sys, "argv", args)
    exploration.main()
    trial = json.loads((output / "1-1.json").read_text())
    assert trial.get("title_wait", 0) == title_wait
    assert trial["campaign_delay"] == trial["delay"] == 128
    assert trial["actions"] == actions


def test_another_game_at_a_new_time_was_rejected_as_a_duplicate_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import train_self_imitation as training

    monkeypatch.setattr(training, "LEVELS", ((1, 1),))
    actions = list(map(int, (Path(__file__).parents[1] / "fixtures/power-1-1.txt").read_text().strip()))
    for delay in (0, 128):
        trial = {"level": [1, 1], "actions": actions, "campaign": True, "campaign_delay": delay, "delay": delay}
        (tmp_path / f"1-1-{delay}.json").write_text(json.dumps(trial))
    states, controls, labels, _ = samples([tmp_path], "cpu", campaign=True)
    n = len(actions)
    assert labels.tolist() == actions * 2
    assert controls[0].sum() == controls[n].sum() == 0
    assert not np.array_equal(states[:n], states[n:])


def test_later_start_button_was_mistaken_for_a_duplicate_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import train_self_imitation as training

    monkeypatch.setattr(training, "LEVELS", ((1, 1),))
    actions = list(map(int, (Path(__file__).parents[1] / "fixtures/power-1-1.txt").read_text().strip()))
    for wait in (0, 36):
        trial = {"level": [1, 1], "actions": actions, "campaign": True, "delay": 0, "title_wait": wait}
        (tmp_path / f"1-1-{wait}.json").write_text(json.dumps(trial))
    _, _, labels, _ = samples([tmp_path], "cpu", campaign=True)
    assert labels.tolist() == actions * 2
    env = power_on()
    assert enter_level(env, (1, 1), title_wait=36) == 245
    assert bytes(env.ram_buffer()[0x7A7:0x7AE]).hex() == "d8bb0a7c689041"


@pytest.mark.parametrize("scenario", ["entry", "delay", "ending"])
def test_emulator_timing_lost_every_frame_outside_player_control(
    scenario: str, final_level_trace: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    import torch
    from scripts import evaluate_levels as evaluation

    # One unit per real NES frame, so the benchmark must account for exactly the frames played.
    frames = 0
    backend = type(power_on())
    step = backend.step_raw

    def counted(env: object, buttons: int) -> None:
        nonlocal frames
        step(env, buttons)
        frames += 1

    model = network(16, "cpu").eval()
    controls = iter(map(int, final_level_trace)) if scenario == "ending" else iter(())

    def scores(obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        return torch.eye(8)[[next(controls, 3)]]

    monkeypatch.setattr(backend, "step_raw", counted)
    monkeypatch.setattr(evaluation, "time", SimpleNamespace(perf_counter=lambda: float(frames)))
    monkeypatch.setattr(model, "forward", scores)
    if scenario == "entry":
        monkeypatch.setattr(evaluation, "load_policy", lambda *args: model)
        (row,) = evaluation.campaign(Path("unused"), False)
        assert row["entry_frames"] > 0
    else:
        level, delay = ((8, 4), 0) if scenario == "ending" else ((1, 2), 520)
        (row,) = play_batch(model, [start(level)], level, (delay,), False)
        assert row["clear"] == (scenario == "ending")
    assert frames > row["frames"]
    assert row["emulator_seconds"] == row["seconds"] == frames


def test_two_clean_starts_reached_the_same_flag_one_decision_apart(tmp_path: Path) -> None:
    # Seed 830, the first route that cleared 1-3 at all seven starting delays.
    buttons = (
        "5553444444444443444444444333330444444444444334444333334444444443333444443333444444444444366666644443"
        "3333111114444444444334444444443333333344444333333344446666664444555555144444333344444433333444333344"
        "4444443600000044440444444433333444444444445555533334444433333333333333333344444443333111111444444334"
        "440"
    )
    record = {"level": [1, 3], "delay": 0, "lengths": {"0": 302, "7": 303}, "actions": list(map(int, buttons))}
    (tmp_path / "1-3.json").write_text(json.dumps(record))
    _, controls, labels, returns = samples([tmp_path], "cpu")
    assert len(labels) == 605
    assert not controls[302].any()
    assert returns[0].item() == pytest.approx((501 * 0.997**301 - 1) / 500, abs=1e-6)
    assert returns[302].item() == pytest.approx((501 * 0.997**302 - 1) / 500, abs=1e-6)


def test_identical_swim_inputs_after_waiting_forced_an_early_departure_and_death_at_x683(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib

    import torch
    from mario_rl.environment.controls import BUTTONS
    from mario_rl.models.level_policy import SIZE
    from scripts.train_self_imitation import episode

    # This 2-2 clear started swimming at 370. The same inputs at 371 led into an enemy.
    buttons = (Path(__file__).parents[1] / "fixtures/departure-2-2.txt").read_text().strip()
    actions = list(map(int, buttons))
    level = (2, 2)
    env = start(level)
    for _ in range(12):
        env.step_raw(0)
    for a in actions[:146] + actions[147:]:
        if advance(env, a):
            break
    assert env.is_dying and env.x_pos == 683

    states, past, labels, _ = episode({"level": level, "delay": 12, "actions": actions})
    assert labels[146:148].tolist() == [0, 2]
    assert np.array_equal(past[146], past[147])
    assert not np.array_equal(states[146], states[147])
    assert np.array_equal(states[146, :SIZE], states[147, :SIZE])
    assert not states[:67, SIZE:].any() and not states[148:, SIZE:].any()
    digits = np.packbits(states[146:148, SIZE:] != 0, axis=-1)
    assert digits.tolist() == [[3, 7, 1], [3, 7, 0]]

    model = network(16, "cpu", size=states.shape[1]).eval()
    steps = iter(range(len(actions)))

    def scores(obs: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        i = next(steps)
        np.testing.assert_array_equal(obs.numpy()[0], states[i])
        np.testing.assert_array_equal(history.numpy()[0], past[i])
        return torch.eye(8)[[actions[i]]]

    monkeypatch.setattr(model, "forward", scores)
    (result,) = play_batch(model, [start(level)], level, (12,), False)
    assert result["clear"] and result["decisions"] == len(actions)
    pad = bytes(BUTTONS[a] for a in actions)
    assert result["controls_sha256"] == hashlib.sha256(pad).hexdigest()
    assert result["nonidle_sha256"] == hashlib.sha256(pad.replace(b"\0", b"")).hexdigest()
    assert result["idle_decisions"] == pad.count(0)


def test_power_on_starts_on_the_title_screen_and_ends_on_first_death() -> None:
    env = power_on()
    enter_level(env, (1, 1))
    assert (env.world, env.stage, env.x_pos, env.time, env.life) == (1, 1, 40, 400, 2)
    assert any(advance(env, 3) for _ in range(120))
    assert env.is_dying and not env.flag_get
    assert not confirm_finish(env, (1, 1), False)[0]


@pytest.fixture
def final_level_trace() -> str:
    # First independently replayed 8-4 clear, from seed 115.
    return (
        "66666000000777733333344444443333377777444444444333334444444443333222223334444444444444444447777744444444"
        "44433333333444444433553334444444333333112223333777744444477777111334444433334444444444444443333333444444"
        "44444333333377774444444444444433333444333334444444443333333333333444445555333333333333333344444444444333"
        "34444444443333444444333344444444444344444477777444444443344422222653223666333700000000000000000000000000"
        "00000000000000000444443333333333333333333334444444444443333333444444444477766666333333333214444444333334"
        "44334470000000000000000000000000000000000000000004443333444445555344444444000005504433333344444334445555"
        "44444455555533333355544000000030033334333333333444445000222222444444444444222244400000033555555444443333"
        "34444443332222220003333334440004344444333332222222440000000000000000000000000000000000000000000033444444"
        "33333333334444444433733300004446666664444444433334444443355333344433332223222221111"
    )


def test_default_search_could_never_enter_the_required_8_4_pipe(
    final_level_trace: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first pipe returns Mario to the same room, well beyond the loop at x=800.
    prefix = {"level": [8, 4], "delay": 0, "prefixes": {"0x65": list(map(int, final_level_trace[:151]))}}
    path = tmp_path / "before-pipe.json"
    path.write_text(json.dumps(prefix))
    args = ["explore_levels", "--levels", "8-4", "--workers", "1", "--budget", "80"]
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(tmp_path), "--resume", str(path)])
    main()
    result = json.loads((tmp_path / "8-4.json").read_text())
    assert result["frontier"]["0x65"] > 1600


def test_final_axe_was_counted_before_the_victory_sequence_finished(final_level_trace: str) -> None:
    env = start((8, 4))
    for action in map(int, final_level_trace):
        if advance(env, action):
            break
    assert env.flag_get and env.x_pos == 4816
    assert confirm_finish(env, (8, 4), False)[0]
    assert env.x_pos == 4985 and env.ram_buffer()[0x772] == 4


def test_training_replayed_identical_frames_on_every_refit_but_changed_inputs_must_be_verified(
    tmp_path: Path, final_level_trace: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import train_self_imitation as training

    record = {"level": [8, 4], "delay": 0, "actions": list(map(int, final_level_trace))}
    trace = tmp_path / "8-4.json"
    trace.write_text(json.dumps(record))
    cache = tmp_path / "verified"
    original = training.start
    starts = []

    def counted(level: tuple[int, int]) -> object:
        starts.append(level)
        return original(level)

    monkeypatch.setattr(training, "start", counted)
    first = samples([tmp_path], "cpu", cache=cache)
    second = samples([tmp_path], "cpu", cache=cache)
    timed, *_ = samples([tmp_path], "cpu", cache=cache, countdown=True)
    assert starts == [(8, 4)]
    assert timed.shape[1] == first[0].shape[1] + 24
    assert timed[:, : first[0].shape[1]].equal(first[0])
    for before, after in zip(first, second, strict=True):
        assert before.equal(after)
    trace.write_text(json.dumps(record | {"actions": record["actions"][:-1]}))
    with pytest.raises(ValueError, match="failed to reproduce"):
        samples([tmp_path], "cpu", cache=cache)
    assert starts == [(8, 4), (8, 4)]


def test_unsolved_route_could_not_seed_the_next_search(tmp_path: Path) -> None:
    prefix = search((1, 1), budget=7, seed=2, delays=[0], pipes=False)
    assert not prefix["actions"]
    (tmp_path / "1-1.json").write_text(json.dumps(prefix))
    result = search((1, 1), budget=1, seed=3, delays=[0], pipes=False, prior=tmp_path)
    assert result["decisions"] == 1 + len(max(prefix["prefixes"].values(), key=len))


def test_campaign_and_fresh_6_4_needed_different_first_actions_but_looked_identical() -> None:
    from mario_rl.models.level_policy import observe

    # Omen at the first controlled frame of 6-4. The campaign jumps, the single-level run doesn't.
    with np.load(Path(__file__).parents[1] / "fixtures/campaign-6-4.npz") as data:
        campaign = data["ram"]
    fresh = start((6, 4))
    assert not np.array_equal(observe(campaign), observe(fresh.ram_buffer()))
