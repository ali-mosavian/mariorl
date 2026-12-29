"""An in-flight wrong input killed a real 1-1 run even with the correct command history."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from mario_rl.environment.fceumm import advance
from mario_rl.environment.fceumm import idle
from mario_rl.environment.fceumm import start
from mario_rl.mcts.rollout import End
from mario_rl.mcts.rollout import decode
from mario_rl.mcts.rollout import end_state
from mario_rl.mcts.rollout import pad
from mario_rl.models.reaction import Memory

DATA = Path(__file__).parents[1] / "fixtures/moving-1-1.json"


def test_moving_error_keeps_pre_input_ram_and_intended_history_until_the_response() -> None:
    sample = json.loads(DATA.read_text())
    prefix = decode(sample["expected"])
    wanted = prefix[-1]
    actual = sample["forced"]
    prediction = decode(sample["forecast"])
    recovered = decode(sample["recovered"])
    plain = decode(sample["plain"])
    level = tuple(sample["level"])
    seen = []

    def recover(before: np.ndarray, now: np.ndarray, history: np.ndarray, sent: int, received: int) -> bytes:
        assert before.tobytes() == zlib.decompress(base64.b64decode(sample["prior"]))
        assert now.tobytes() == zlib.decompress(base64.b64decode(sample["after"]))
        np.testing.assert_array_equal(history, pad(prefix[:-1]))
        assert (sent, received) == (wanted, actual)
        seen.append((sent, received))
        return prediction

    memory = Memory({}, movement=recover)
    game = start(level)
    broken = start(level)
    assert idle(game, sample["delay"]) and idle(broken, sample["delay"])
    received = -1
    for i, command in enumerate(prefix):
        memory.observe(game.ram_buffer(), received)
        assert memory.issue(command) == command and not seen
        received = actual if i == len(prefix) - 1 else command
        assert not advance(game, received) and not advance(broken, received)
    for act in plain:
        if advance(broken, act):
            break
    assert end_state(broken, level, False)[0] == End.DEATH
    for i, command in enumerate(recovered):
        memory.observe(game.ram_buffer(), received)
        np.testing.assert_array_equal(memory.commands, pad(prefix + recovered[:i]))
        received = memory.issue(0 if i < len(prediction) else command)
        assert received == command
        if advance(game, received):
            break
    assert seen == [(wanted, actual)]
    assert memory.mismatches == memory.repairs == 1
    assert hashlib.sha256(game.ram_buffer()).hexdigest() == sample["final"]
    assert end_state(game, level, False)[0] == End.WIN


def test_second_mistake_discards_a_now_invalid_prediction() -> None:
    game = start((1, 1))
    choices = iter([bytes([3, 5, 4]), b""])
    agent = Memory({}, movement=lambda *args: next(choices))
    agent.observe(game.ram_buffer(), -1)
    assert agent.issue(4) == 4
    agent.observe(game.ram_buffer(), 3)
    assert agent.issue(2) == 3
    agent.observe(game.ram_buffer(), 4)
    assert agent.issue(7) == 7
    assert agent.mismatches == 2 and agent.repairs == 1


@pytest.mark.parametrize("mode", ["forecast", "policy", "value"])
def test_exported_response_hands_control_back_to_the_actor_only_for_the_ninth_option(tmp_path: Path, mode: str) -> None:
    import torch

    from mario_rl.models.moving import HORIZON, N, Intent, Ranking, load_response
    from mario_rl.training.recovery_eval import digest, moving_controller

    sample = json.loads(DATA.read_text())
    prefix = decode(sample["expected"])
    before = np.frombuffer(zlib.decompress(base64.b64decode(sample["prior"])), np.uint8)
    after = np.frombuffer(zlib.decompress(base64.b64decode(sample["after"])), np.uint8)
    prediction = decode(sample["forecast"])
    assert len(prediction) == HORIZON
    network = Intent(16)
    rank = Ranking()
    other = (prediction[0] + 1) % N
    with torch.no_grad():
        for model in (network, rank):
            for param in model.parameters():
                param.zero_()
        network.layers[-1].bias.view(HORIZON, N)[torch.arange(HORIZON), list(prediction)] = 2
        scores = rank.net[-1].bias.view(3, N + 1)
        scores[0, other] = 3
        scores[1, N] = 4
    path = tmp_path / "recovery.pt"
    teacher = "a" * 64
    torch.save(
        {
            "mode": mode,
            "teacher": teacher,
            "horizon": HORIZON,
            "width": 16,
            "predictor": network.state_dict(),
            "rankers": [rank.state_dict()],
        },
        path,
    )
    with pytest.raises(ValueError, match="different teacher"):
        load_response(path, "b" * 64)
    with pytest.raises(ValueError, match="changed during play"):
        moving_controller(path, "c" * 64, teacher)
    model = moving_controller(path, digest(path), teacher)
    result = model(before, after, pad(prefix[:-1]), prefix[-1], sample["forced"])
    assert result == {"policy": bytes([other]) + prediction[1:], "forecast": prediction, "value": b""}[mode]


@pytest.mark.parametrize("cut", [0, 3, 73, 256])
def test_long_forecast_returns_control_at_the_first_stop_without_sending_a_ninth_button(
    tmp_path: Path, cut: int
) -> None:
    import torch

    from mario_rl.models.moving import Intent, N, load_response

    sample = json.loads(DATA.read_text())
    prefix = decode(sample["expected"])
    before = np.frombuffer(zlib.decompress(base64.b64decode(sample["prior"])), np.uint8)
    after = np.frombuffer(zlib.decompress(base64.b64decode(sample["after"])), np.uint8)
    continuation = decode(sample["recovered"])[:256]
    net = Intent(16)
    net.layers[-1] = torch.nn.Linear(16, len(continuation) * (N + 1))
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        bias = net.layers[-1].bias.view(-1, N + 1)
        bias[torch.arange(len(continuation)), list(continuation)] = 2
        if cut < len(continuation):
            bias[cut, N] = 4
    path = tmp_path / "long.pt"
    teacher = "a" * 64
    spec = {
        "mode": "forecast",
        "teacher": teacher,
        "horizon": len(continuation),
        "stop": True,
        "width": 16,
        "predictor": net.state_dict(),
    }
    torch.save(spec, path)
    response = load_response(path, teacher)
    assert response(before, after, pad(prefix[:-1]), prefix[-1], sample["forced"]) == continuation[:cut]
    for wrong in ({"mode": "value"}, {"stop": False}, {"horizon": 64}):
        torch.save(spec | wrong, path)
        with pytest.raises(ValueError, match="horizon"):
            load_response(path, teacher)
