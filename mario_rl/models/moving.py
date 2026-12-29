"""Neural command prediction and correction after a moving input is changed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F

from mario_rl.environment.controls import BUTTONS
from mario_rl.mcts.forecast import signed
from mario_rl.models.level_policy import COUNTDOWN_SIZE
from mario_rl.models.level_policy import HISTORY
from mario_rl.models.level_policy import observe

HORIZON = 64
LONG_HORIZON = 256
N = len(BUTTONS)
WIDTH = 1024
MIN_X = 72


class Intent(nn.Module):
    def __init__(self, width: int = WIDTH, *, stop: bool = False) -> None:
        super().__init__()
        self.horizon = LONG_HORIZON if stop else HORIZON
        self.choices = N + int(stop)
        self.layers = nn.Sequential(
            nn.Linear(COUNTDOWN_SIZE + HISTORY * N + N, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, self.horizon * self.choices),
        )

    def forward(self, state: Tensor, history: Tensor, command: Tensor) -> Tensor:
        h = history.flatten(1)
        x = torch.cat((state.float() / 128, h, command * 2), 1)
        return self.layers(x).view(-1, self.horizon, self.choices)


def inputs(ram: np.ndarray, history: np.ndarray, act: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
    obs = observe(ram, COUNTDOWN_SIZE, history=history)
    return torch.from_numpy(obs), torch.from_numpy(history), torch.from_numpy(np.eye(N, dtype=np.float32)[act])


OPTIONS = N + 1
HIDDEN = 128
PAST = 6
AHEAD = 12
PHYSICAL = 28
FEATURES = PHYSICAL + (PAST + AHEAD + 2) * 5


def keys(cmd: int) -> tuple[int, ...]:
    b = BUTTONS[cmd]
    return tuple(int(bool(b & i)) for i in [128, 64, 1, 2, 32])


def player(r: np.ndarray) -> list:
    return [
        signed(int(r[0x57])) / 40,
        signed(int(r[0x9F])) / 5,
        int(r[0x433]) / 255,
        int(r[0x400]) / 255,
        int(r[0x416]) / 255,
        int(r[0x1D] == 0),
        int(r[0x1D] == 1),
        int(r[0x1D] == 2),
        int(r[0x45] == 2),
        int(r[0x0E] == 8),
        int(r[0xCE]) / 255,
    ]


def describe(
    before: np.ndarray, now: np.ndarray, history: bytes, wanted: int, actual: int, forecast: bytes
) -> np.ndarray:
    if wanted == actual or len(forecast) < AHEAD:
        raise ValueError("An unexpected command and a complete prediction are required")
    x0 = int(before[0x6D]) * 256 + int(before[0x86])
    x1 = int(now[0x6D]) * 256 + int(now[0x86])
    dx = (x1 - x0 + 32768) % 65536 - 32768
    dy = (int(now[0xCE]) - int(before[0xCE]) + 128) % 256 - 128
    actions = history[-PAST:].rjust(PAST, b"\0") + bytes([wanted, actual]) + forecast[:AHEAD]
    bits = [x for a in actions for x in keys(a)]
    pre, post = player(before), player(now)
    motion = [dx / 10, dy / 16, post[0] - pre[0], post[1] - pre[1], int(before[0x74E] == 0), int(before[0x756] != 0)]
    return np.asarray(pre + post + motion + bits, dtype=np.float32)


class Ranking(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, 3 * OPTIONS),
        )

    def forward(self, x: Tensor, expected: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        policy, finish, death = self.net(x).chunk(3, dim=1)
        return policy + 1.5 * F.one_hot(expected, OPTIONS), finish, death


def decisions(result: tuple[Tensor, Tensor, Tensor], expected: Tensor) -> dict:
    policy, finish, death = result
    estimated = finish.sigmoid() - 0.20 * death.sigmoid()
    default = estimated.gather(1, expected[:, None])
    gap = estimated.amax(1, keepdim=True) - default
    chosen = estimated.argmax(1)
    return {
        "imitate": policy.argmax(1),
        "value": torch.where(gap.squeeze(1) > 0.05, chosen, expected),
        "combined": (policy.softmax(1) + 2 * estimated).argmax(1),
    }


def choose(groups: dict[str, list[Ranking]], x: Tensor, expected: Tensor) -> dict[str, Tensor]:
    result = {"memory": torch.full_like(expected, OPTIONS - 1), "forecast": expected}
    for arm, models in groups.items():
        scores = [m(x, expected) for m in models]
        logits = tuple(torch.stack(xs).mean(0) for xs in zip(*scores, strict=True))
        acts = decisions(logits, expected)
        if arm == "policy":
            result["policy"] = acts["imitate"]
        elif arm == "risk":
            result["risk"] = acts["imitate"]
            result["value"] = acts["value"]
            result["combined"] = acts["combined"]
    return result


@dataclass(frozen=True, slots=True)
class MovingResponse:
    predictor: Intent
    groups: dict[str, list[Ranking]]
    mode: str

    @torch.inference_mode()
    def __call__(self, before: np.ndarray, now: np.ndarray, past: np.ndarray, wanted: int, actual: int) -> bytes:
        x = int(before[0x6D]) * 256 + int(before[0x86])
        moving = abs(signed(int(before[0x57]))) >= 8 or bool(before[0x9F])
        if not (96 <= x < 32768 and before[0x0E] == 8 and moving):
            return b""
        logits = self.predictor(*inputs(before[None], past[None], np.array([wanted])))
        plan = logits.argmax(2)[0].to(torch.uint8).numpy().tobytes()
        if self.mode == "forecast":
            return plan.partition(bytes([N]))[0]
        history = past.argmax(1).astype(np.uint8).tobytes()
        data = describe(before, now, history, wanted, actual, plan)
        result = choose(self.groups, torch.from_numpy(data[None]), torch.tensor([plan[0]]))
        button = int(result[self.mode][0])
        # The ninth option hands control straight back to the original policy.
        return b"" if button == N else bytes([button]) + plan[1:]


def load_response(path: Path, teacher: str) -> MovingResponse:
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["teacher"] != teacher:
        raise ValueError("Moving response belongs to a different teacher")
    mode = data["mode"]
    stop = data.get("stop", False)
    if data["horizon"] != (LONG_HORIZON if stop else HORIZON) or (stop and mode != "forecast"):
        raise ValueError("Unsupported prediction horizon for this response")
    if mode not in {"forecast", "policy", "risk", "value", "combined"}:
        raise ValueError("Unknown moving response mode")
    groups = {}
    with torch.random.fork_rng(devices=[]):
        predictor = Intent(data["width"], stop=stop)
        predictor.load_state_dict(data["predictor"])
        if mode != "forecast":
            arm = "policy" if mode == "policy" else "risk"
            if not data["rankers"]:
                raise ValueError("Missing recovery estimates")
            groups[arm] = []
            for weights in data["rankers"]:
                net = Ranking()
                net.load_state_dict(weights)
                groups[arm].append(net.eval())
    return MovingResponse(predictor.eval(), groups, mode)
