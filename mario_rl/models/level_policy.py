"""RAM observations for the self-imitation Q-network."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mario_rl.agent.ddqn_net import get_skip_weight_init
from mario_rl.agent.ddqn_net import set_skip_weight_init
from mario_rl.environment.fceumm import BUTTONS
from mario_rl.models.ram_dqn import RAMDQNNet

if TYPE_CHECKING:
    from mario_rl.models.recovery import RecoveryPolicy

HISTORY = 64
# Level and room, player state, movement, position and subpixel motion.
PLAYER = (
    0x75F,
    0x75C,
    0x74E,
    0x74F,
    0x0E,
    0x1D,
    0x45,
    0x57,
    0x9F,
    0x6D,
    0x86,
    0xB5,
    0xCE,
    0x400,
    0x416,
    0x433,
    0x754,
    0x756,
    0x6DE,
    0x772,
)
OBJECTS = tuple(base + i for base in (0x0F, 0x16, 0x6E, 0x87, 0xCF) for i in range(6))
MOTION = tuple(base + i for base in (0x1E, 0x46, 0x58, 0xA0, 0x401, 0x417, 0x434) for i in range(6))
BLOCKS = slice(0x500, 0x6A0)
INVENTORY = (0x75E, 0x75A)
SCORE = (*range(0x7DE, 0x7E4), *INVENTORY)
BASE_SIZE = 8 * (len(PLAYER) + len(OBJECTS)) + BLOCKS.stop - BLOCKS.start
SCORED_SIZE = BASE_SIZE + 8 * (len(SCORE) + len(MOTION))
SIZE = BASE_SIZE + 8 * (len(INVENTORY) + len(MOTION))
COUNTDOWN = slice(0x7F8, 0x7FB)
COUNTDOWN_SIZE = SIZE + 8 * (COUNTDOWN.stop - COUNTDOWN.start)


def observe(
    ram: np.ndarray, size: int = SIZE, *, history: np.ndarray | None = None, timer_from_first_idle: bool = True
) -> np.ndarray:
    # Preserve low bits of coordinates and flags. No step number or RNG.
    player = np.unpackbits(ram[..., PLAYER], axis=-1) * 255
    objects = np.unpackbits(ram[..., OBJECTS], axis=-1) * 128
    blocks = (ram[..., BLOCKS] != 0).astype(np.uint8) * 64
    if size == BASE_SIZE:
        return np.concatenate((player, objects, blocks), axis=-1)
    # Coins and lives distinguish inherited starts. Earlier checkpoints also expect timer-dependent score digits.
    fields = SCORE if size == SCORED_SIZE else INVENTORY
    inventory = np.unpackbits(ram[..., fields], axis=-1) * 255
    motion = np.unpackbits(ram[..., MOTION], axis=-1) * 96
    parts = [player, objects, blocks, inventory, motion]
    if size == COUNTDOWN_SIZE:
        if history is None:
            raise ValueError("Countdown inputs require the previous controls")
        # Padding is not a button press. A late start can leave fewer than 64 inputs before the jump.
        if timer_from_first_idle:
            waiting = (history[..., -1:, 0] != 0) & ~history[..., 1:].any(axis=(-2, -1))[..., None]
        else:
            waiting = history[..., 0].all(axis=-1, keepdims=True)
        parts.append(np.unpackbits(ram[..., COUNTDOWN], axis=-1) * 255 * waiting)
    return np.concatenate(parts, axis=-1)


def policy_inputs(model: RAMDQNNet | RecoveryPolicy, ram: np.ndarray, history: np.ndarray) -> np.ndarray:
    state = observe(
        ram,
        model.backbone.fc1.in_features,
        history=history,
        timer_from_first_idle=getattr(model, "timer_from_first_idle", True),
    )
    if getattr(model, "observe_clock", False):
        state = np.concatenate((state, np.unpackbits(ram[..., COUNTDOWN], axis=-1) * 255), axis=-1)
    return state


def histories(actions: np.ndarray) -> np.ndarray:
    # Row t contains only controls applied before observation t.
    pad = np.zeros((HISTORY, len(BUTTONS)), dtype=np.float32)
    rows = np.concatenate((pad, np.eye(len(BUTTONS), dtype=np.float32)[actions]))
    return np.lib.stride_tricks.sliding_window_view(rows, HISTORY, axis=0)[:-1].swapaxes(1, 2)


def network(width: int, device: str, size: int = SIZE) -> RAMDQNNet:
    if size not in (BASE_SIZE, SCORED_SIZE, SIZE, COUNTDOWN_SIZE):
        raise ValueError(f"Unknown RAM feature count {size}")
    return RAMDQNNet(
        ram_size=size, num_actions=len(BUTTONS), feature_dim=width, dropout=0.0, action_history_len=HISTORY
    ).to(device)


def load_policy(path: str, device: str) -> RAMDQNNet | RecoveryPolicy:
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    # Linear still initializes on CPU when QR is disabled. Preserve the caller's action RNG.
    skip = get_skip_weight_init()
    try:
        set_skip_weight_init(True)
        with torch.random.fork_rng(devices=[]):
            model = network(checkpoint["width"], device, checkpoint["model"]["backbone.fc1.weight"].shape[1])
    finally:
        set_skip_weight_init(skip)
    model.load_state_dict(checkpoint["model"])
    model.timer_from_first_idle = checkpoint.get("timer_from_first_idle", False)
    if "recovery" in checkpoint:
        from mario_rl.models.recovery import Correction
        from mario_rl.models.recovery import RecoveryPolicy

        actor = checkpoint["recovery"]
        with torch.random.fork_rng(devices=[]):
            head = Correction(actor["width"]).to(device)
        head.load_state_dict(actor["weights"])
        return RecoveryPolicy(model, head, actor["margin"], actor["estimates"]).eval()
    return model.eval()
