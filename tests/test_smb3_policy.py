"""Acceptance checks on an independently trained policy with full rendering."""

import os
from pathlib import Path

import pytest

from smb3.evaluate import continuous
from smb3.teacher import starts

pytestmark = pytest.mark.skipif(
    not all(os.environ.get(key) for key in ("SMB3_ROM", "SMB3_POLICY", "SMB3_TEACHER")),
    reason="Set SMB3_ROM, SMB3_TEACHER and SMB3_POLICY to verify a trained model",
)


def test_repeated_search_queries_recomputed_each_head_and_could_leak_between_policies() -> None:
    import torch

    from smb3.game import BUTTONS
    from smb3.game import RUN
    from smb3.game import Console
    from smb3.observation import observe
    from smb3.policy import Actor

    game = Console()
    game.load(starts(Path(os.environ["SMB3_TEACHER"]))[0].state)
    queries = [observe(game, 0), observe(game, RUN)]
    for _ in range(2):
        policy = Actor(Path(os.environ["SMB3_POLICY"]))
        with torch.inference_mode():
            expected = []
            for x in queries:
                logits, value, _ = policy.net(torch.tensor(list(x), dtype=torch.uint8))
                expected.append((BUTTONS[int(logits.argmax())], value.item()))
        seen = []
        for layer in (policy.net.policy, policy.net.estimate):
            layer.register_forward_hook(lambda module, args, out, seen=seen: seen.append(module))
        for x, target in zip(queries * 2, expected * 2, strict=True):
            assert (policy.action(x), policy.value(x)) == target
        assert seen.count(policy.net.policy) == seen.count(policy.net.estimate) == len(queries)


def test_packed_search_reentered_python_for_each_hidden_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from mario_rl.vector import Dense
    from smb3.game import Console
    from smb3.observation import observe
    from smb3.policy import Actor

    actor = Actor(Path(os.environ["SMB3_POLICY"]))
    if actor.dense is None:
        pytest.skip("Requires a compatible packed CPU kernel")

    def layer_call(*args: object) -> None:
        pytest.fail("A single observation crossed into Python between packed layers")

    monkeypatch.setattr(Dense, "__call__", layer_call)
    game = Console()
    with torch.inference_mode():
        for level in starts(Path(os.environ["SMB3_TEACHER"])):
            game.load(level.state)
            state = observe(game, 0)
            expected = actor.net.encode(torch.tensor(list(state), dtype=torch.uint8))
            assert torch.equal(actor.features(state), expected)
        with pytest.raises(ValueError):
            actor.features(state[:-1])


def test_packed_inference_must_not_silently_substitute_relu_for_a_different_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from smb3.game import Console
    from smb3.observation import observe
    from smb3.policy import Actor
    from smb3.policy import Network

    path = Path(os.environ["SMB3_POLICY"])
    net = Network.load(path)
    net.body[1] = torch.nn.Sigmoid()
    monkeypatch.setattr(Network, "load", lambda _: net)
    policy = Actor(path)
    state = observe(Console(), 0)
    with torch.inference_mode():
        assert torch.equal(policy.features(state), net.encode(torch.tensor(list(state), dtype=torch.uint8)))


def test_one_missing_jump_in_thousands_of_decisions_cost_the_campaign(monkeypatch: pytest.MonkeyPatch) -> None:
    from smb3 import evaluate
    from smb3.game import Console

    console = Console(render=True)
    step = console.step
    frames = 0

    def count(button: int) -> None:
        nonlocal frames
        step(button)
        frames += 1

    def no_search(*args: object) -> None:
        pytest.fail("A greedy campaign read or restored a save state")

    monkeypatch.setattr(console, "step", count)
    monkeypatch.setattr(console, "save", no_search)
    monkeypatch.setattr(console, "restore", no_search)
    monkeypatch.setattr(evaluate, "Console", lambda *, render: console)
    result = continuous(Path(os.environ["SMB3_POLICY"]))
    assert result["frames"] == frames
    expected = [s.course.name for s in starts(Path(os.environ["SMB3_TEACHER"]))]
    assert [r["course"] for r in result["courses"] if r["result"] == "WIN"] == expected
    assert result["completed"]


def test_consolidating_the_campaign_lost_most_of_the_other_verified_starts() -> None:
    import json

    from smb3.evaluate import play
    from smb3.scenarios import CHECK

    folder = Path(os.environ["SMB3_TEACHER"])
    if not (folder / "episodes.json").exists():
        pytest.skip("Requires the verified teacher results")
    seen = {
        (r["course"], r["delay"]) for r in json.loads((folder / "episodes.json").read_text()) if r["result"] == "WIN"
    }
    policy = Path(os.environ["SMB3_POLICY"])
    for level in starts(folder):
        for delay in CHECK:
            if (level.course.name, delay) in seen:
                row = play(policy, level, delay, None)
                assert row["result"] == "WIN", row


@pytest.mark.parametrize(("course", "seed"), [("1-6", 3006), ("1-4", 3003)])
def test_short_horizon_search_abandoned_a_winning_policy_and_fell_in_a_pit(course: str, seed: int) -> None:
    from smb3.collect import Trial
    from smb3.collect import collect
    from smb3.policy import actor

    level = next(s for s in starts(Path(os.environ["SMB3_TEACHER"])) if s.course.name == course)
    row, _ = collect(level, Trial(0, seed, 0), actor(Path(os.environ["SMB3_POLICY"])))
    assert row["counts"]["values"] and row["counts"]["explore"]
    assert row["result"] == "WIN", row
