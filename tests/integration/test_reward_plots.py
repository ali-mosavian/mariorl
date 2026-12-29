"""Run telemetry must distinguish a scored death, a capped search and a completed level."""

import csv
import json
import sys
import threading
from contextlib import closing
from pathlib import Path
from typing import Any

import gymnasium as gym
import pytest
import torch
from PIL import Image
from click.testing import CliRunner

from mario_rl.core.level_rates import DistributedRates
from mario_rl.environment.factory import create_mario_env
from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import position
from mario_rl.environment.fceumm import start
from mario_rl.environment.level_reward import level_reward
from mario_rl.models.level_policy import network
from scripts import mcts_self_play
from scripts import ppo_vec
from scripts import train_self_imitation
from scripts.evaluate_levels import evaluate
from scripts.evaluate_levels import play_batch

FIXTURES = Path(__file__).parents[1] / "fixtures"


def plotted(path: Path) -> list[dict]:
    with Image.open(path) as image:
        assert image.format == "PNG" and image.width > 800
        image.verify()
    with path.with_suffix(".csv").open() as stream:
        return list(csv.DictReader(stream))


def test_async_ppo_reported_nan_reward_before_the_first_life_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gym.vector, "AsyncVectorEnv", gym.vector.SyncVectorEnv)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = "--envs 1 --steps 2 --rollout-steps 2 --update-epochs 1 --minibatch-size 2".split()
    result = CliRunner().invoke(ppo_vec.main, [*args, "--save-dir", str(tmp_path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert "No lives completed" in result.output and "reward: nan" not in result.output.lower()
    (folder,) = tmp_path.glob("vec_ppo_*")
    assert not list(folder.glob("rewards.*"))


@pytest.mark.parametrize("discount", [None, 0.99])
def test_async_ppo_missed_two_1_4_deaths_above_minus_ten_and_never_plotted_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, discount: float | None
) -> None:
    gamma = 0.997 if discount is None else discount
    with closing(create_mario_env((1, 4), gamma=gamma)) as env:
        _, start_info = env.reset()
        reward = 0.0
        for _ in range(26):
            _, step, done, _, info = env.step(3)
            reward += step
        assert done and not info["flag_get"] and reward > -10
        speed = (info["x_pos"] - start_info["x_pos"]) / (start_info["time"] - info["time"])

    original = ppo_vec.PPONetwork.get_action_and_value

    def run_right(
        model: ppo_vec.PPONetwork,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        if action is None:
            action = torch.full((len(x),), 3, device=x.device)
        return original(model, x, action, action_history)

    monkeypatch.setattr(ppo_vec.PPONetwork, "get_action_and_value", run_right)
    monkeypatch.setattr(gym.vector, "AsyncVectorEnv", gym.vector.SyncVectorEnv)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = "--level 1,4 --envs 1 --steps 54 --rollout-steps 18 --update-epochs 1 --minibatch-size 18".split()
    if discount is not None:
        args.extend(["--gamma", str(discount)])
    result = CliRunner().invoke(ppo_vec.main, [*args, "--save-dir", str(tmp_path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    (folder,) = tmp_path.glob("vec_ppo_*")
    with (folder / "worker_0.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    assert [int(r["deaths"]) for r in metrics] == [0, 1, 2]
    points = plotted(folder / "rewards.png")
    assert [int(p["episodes"]) for p in points] == [1, 2]
    for point in points:
        assert int(point["attempts"]) == 1 and int(point["clears"]) == 0
        assert float(point["mean_reward"]) == pytest.approx(reward)
    with (folder / "attempts_0.csv").open() as stream:
        lives = list(csv.DictReader(stream))
    assert [int(r["steps"]) for r in lives] == [26, 53]
    assert [float(r["speed"]) for r in lives] == pytest.approx([speed, speed])


def test_refresh_plots_seven_fresh_lives_without_the_22_retries_or_duplicate_shutdown_samples(tmp_path: Path) -> None:
    raw = (FIXTURES / "attempts-restore.csv").read_bytes()
    file = tmp_path / "attempts_0.csv"
    split = raw.index(b"False") + 2
    file.write_bytes(raw[:split])
    rates = DistributedRates(tmp_path)
    rates.refresh()
    assert not (tmp_path / "rewards.png").exists()
    file.write_bytes(raw)
    rates.refresh()
    rates.refresh()
    (point,) = plotted(tmp_path / "rewards.png")
    rows = [r for r in csv.DictReader(raw.decode().splitlines()) if r["restored"] == "False"]
    assert int(point["attempts"]) == len(rows) == 7
    assert int(point["clears"]) == sum(int(r["flags"]) for r in rows)
    assert float(point["mean_reward"]) == pytest.approx(sum(float(r["reward"]) for r in rows) / len(rows))


def test_mcts_cap_did_not_reach_a_death_and_has_no_terminal_reward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mario_single_env")
    args = ["play", "--levels", "1-1", "--cap", "20", "--output", str(tmp_path), "--workers", "1"]
    monkeypatch.setattr(sys, "argv", args)
    mcts_self_play.main()
    (attempt,) = json.loads((tmp_path / "attempts.json").read_text())
    assert attempt["reason"] == "decision cap"
    (point,) = plotted(tmp_path / "rewards.png")
    assert point["attempts"] == "1" and point["scored"] == "0" and not point["mean_reward"]
    assert point["clears"] == "0"


@pytest.mark.parametrize("win", [True, False])
def test_greedy_reward_equals_real_four_frame_returns_including_the_final_decision(win: bool) -> None:
    pytest.importorskip("mario_single_env")
    level = (1, 1)
    trace = json.loads((FIXTURES / "mcts-1-2.json").read_text())[0] if win else "3" * 27
    env = start(level)
    expected = 0.0
    for i, button in enumerate(trace):
        prev = position(env)
        done = advance(env, int(button))
        expected += 0.997**i * level_reward(prev, position(env), done, env.flag_get)
        if done:
            break
    assert done and bool(env.flag_get) == win
    model = network(16, "cpu").eval()
    controls = iter(map(int, trace))
    model.forward = lambda obs, past: torch.eye(8)[[next(controls)]]
    (trial,) = play_batch(model, [start(level)], level, (0,), False)
    assert trial["clear"] == win
    assert trial["discounted_return"] == pytest.approx(expected)


def test_policy_fit_plots_real_evaluation_before_training_and_after_the_last_epoch_without_changing_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mario_single_env")
    delay, trace = json.loads((FIXTURES / "mcts-4-1.json").read_text())[0]
    data = tmp_path / "demos"
    data.mkdir()
    (data / "4-1.json").write_text(json.dumps({"level": [4, 1], "delay": delay, "actions": list(map(int, trace))}))
    args = ["train", str(data), "--device", "cpu", "--epochs", "1", "--width", "16", "--batch", "512"]
    path = tmp_path / "net.pt"
    probes = []

    def observe(*args: Any, **kwargs: Any) -> list[dict]:
        probes.append(threading.current_thread())
        return play_batch(*args, **kwargs)

    monkeypatch.setattr(train_self_imitation, "play_batch", observe)
    monkeypatch.setattr(
        sys, "argv", [*args, "--output", str(path), "--reward-levels", "1-1", "--reward-delays", "0", "4"]
    )
    train_self_imitation.main()
    before, after = plotted(path.with_suffix(".rewards.png"))
    assert len(probes) == 2 and probes[0] is probes[1] and probes[0] is not threading.current_thread()
    assert [int(r["epoch"]) for r in (before, after)] == [0, 1]
    expected = evaluate(path, (1, 1), [0, 4], False, 1)
    trials = [json.loads(line) for line in path.with_suffix(".rewards.jsonl").read_text().splitlines()]
    assert [(r["epoch"], r["delay"]) for r in trials] == [(0, 0), (0, 4), (1, 0), (1, 4)]
    assert [r["controls_sha256"] for r in trials[-2:]] == [r["controls_sha256"] for r in expected]
    assert int(after["attempts"]) == 2 and int(after["clears"]) == sum(r["clear"] for r in expected)
    assert float(after["mean_reward"]) == pytest.approx(sum(r["discounted_return"] for r in expected) / 2)
    other = tmp_path / "plain.pt"
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(other), "--reward-every", "0"])
    train_self_imitation.main()
    assert not other.with_suffix(".rewards.png").exists()
    saved = torch.load(path, weights_only=True)
    reference = torch.load(other, weights_only=True)
    for k, value in saved["model"].items():
        assert torch.equal(value, reference["model"][k])


def test_first_clear_count_used_to_collide_with_the_fifty_percent_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from mario_rl.core.reward_plot import RewardPlot

    collisions = []
    observed = []
    render = FigureCanvasAgg.print_png

    def inspect(canvas: FigureCanvasAgg, path: Path) -> None:
        render(canvas, path)
        rates = canvas.figure.axes[-1]
        renderer = canvas.get_renderer()
        for count in rates.texts:
            observed.append(count.get_text())
            bounds = count.get_window_extent(renderer)
            for label in rates.get_yticklabels():
                if bounds.overlaps(label.get_window_extent(renderer)):
                    collisions.append((count.get_text(), label.get_text()))

    monkeypatch.setattr(FigureCanvasAgg, "print_png", inspect)
    chart = RewardPlot(tmp_path / "reward.png", "Moving recovery", seconds=3600)
    for count, (wins, average) in enumerate([(58, 28.96), (63, 31.28), (74, 37.24), (77, 37.82)]):
        chart.record([(average, i < wins) for i in range(256)], step=count)
    chart.flush()
    assert "58/256" in observed
    assert not collisions


@pytest.mark.parametrize("series", ["guided", "selected"])
def test_resuming_seven_rounds_temporarily_erased_recent_rewards(tmp_path: Path, series: str) -> None:
    from scripts.recovery_self_play import plots

    name = tmp_path / f"{series}.rewards.png"
    data = [[(-1.0, False), (94.97868541801762, True)], [(None, False), (110.53646646588207, True)]]
    chart = plots(tmp_path)[series]
    for n, game in enumerate(data, 6):
        chart.record(game, step=n)
    original = plotted(name)
    image = name.read_bytes()
    (tmp_path / "latest.json").write_text(json.dumps({"completed": 7}))
    chart = plots(tmp_path)[series]
    chart.record(data[0], step=6)
    assert plotted(name) == original
    assert name.read_bytes() == image
    chart.record(data[1], step=7)
    assert plotted(name) == original
    chart.record([(104.34765907522447, True)], step=8)
    fresh = plotted(name)
    assert fresh[:2] == original
    assert len(fresh) == 3 and fresh[-1]["round"] == "8" and fresh[-1]["clears"] == "1"
