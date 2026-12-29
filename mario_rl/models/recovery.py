"""Residual controller and matched continuation predictions for pre-trained RAM policies."""

from __future__ import annotations

import torch
from torch import Tensor
from torch import nn

from mario_rl.environment.fceumm import BUTTONS
from mario_rl.models.level_policy import COUNTDOWN
from mario_rl.models.level_policy import OBJECTS
from mario_rl.models.level_policy import PLAYER
from mario_rl.models.ram_dqn import RAMBackbone
from mario_rl.models.ram_dqn import RAMDQNNet

ACTIONS = len(BUTTONS)
KEEP = ACTIONS
CLOCK = 8 * (COUNTDOWN.stop - COUNTDOWN.start)
KINEMATICS = 8 * (len(PLAYER) + len(OBJECTS))
RECENT = 12
FEATURES = KINEMATICS + CLOCK + (RECENT + 4) * ACTIONS


def features(state: Tensor, past: Tensor, base: Tensor) -> tuple[Tensor, Tensor]:
    action = base.argmax(1, keepdim=True)
    choice = torch.zeros_like(base).scatter_(1, action, 1)
    confidence = ((base - base.amax(1, keepdim=True)) / 6).clamp(min=-1)
    recent = past[:, -RECENT:]
    data = torch.cat(
        (
            state[:, :KINEMATICS].float() / 255,
            state[:, -CLOCK:].float() / 255,
            recent.flatten(1) * 2,
            recent[:, -1] * 4,
            past.mean(1) * 2,
            choice * 3,
            confidence,
        ),
        dim=1,
    )
    return data, action.squeeze(1)


class Correction(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width
        self.hidden = nn.Sequential(
            nn.Linear(FEATURES, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.out = nn.Linear(width, 3 * ACTIONS + 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, data: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.out(self.hidden(data)).split((ACTIONS + 1, ACTIONS, ACTIONS), dim=1)


def apply_correction(logits: Tensor, original: Tensor, margin: float) -> Tensor:
    # KEEP competes with the eight real controls. It can never become a ninth button.
    return logits[:, :ACTIONS].scatter_reduce(1, original[:, None], logits[:, KEEP:] + margin, reduce="amax")


class RecoveryPolicy(nn.Module):
    observe_clock = True

    def __init__(self, base: RAMDQNNet, head: Correction, margin: float, estimates: bool) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.correction = head
        self.timer_from_first_idle = base.timer_from_first_idle
        self.estimates = estimates
        self.margin = margin

    @property
    def backbone(self) -> RAMBackbone:
        return self.base.backbone

    def predict(self, state: Tensor, past: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scores = self.base(state[:, :-CLOCK], past)
        data, base = features(state, past, scores)
        changes, q, risk = self.correction(data)
        return apply_correction(changes, base, self.margin), q, risk

    def forward(self, state: Tensor, past: Tensor) -> Tensor:
        return self.predict(state, past)[0]

    def analyze(self, state: Tensor, past: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scores, q, risk = self.predict(state, past)
        return scores, q.sigmoid(), risk.sigmoid()
