"""State used by search includes mutable wrappers above the NES emulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class BranchState:
    emulator: Any
    x: int
    controls: tuple[int, ...]
    frames: tuple[np.ndarray, ...]


class MarioBranch:
    def __init__(self, env: Any) -> None:
        self.env = env
        self.nes = env.base_env.env
        if not hasattr(self.nes, "save_search"):
            raise RuntimeError("MCTS requires the exact NES state API. Build with patches/cpu/build.sh.")
        self.stack = env.fstack
        self.wrappers = env.env
        try:
            self.history = self.wrappers.get_wrapper_attr("action_history")
            self.read_history = self.wrappers.get_wrapper_attr("_get_action_history_array")
        except AttributeError:
            self.history = None

    @property
    def unwrapped(self) -> MarioBranch:
        return self

    def dump_state(self) -> BranchState:
        frames = tuple(f.copy() for f in self.stack.frames) if self.stack is not None else ()
        return BranchState(
            self.nes.save_search(),
            self.wrappers.get_wrapper_attr("previous_x"),
            tuple(self.history) if self.history is not None else (),
            frames,
        )

    def load_state(self, state: BranchState) -> None:
        self.nes.restore_search(state.emulator)
        self.wrappers.set_wrapper_attr("previous_x", state.x)
        if self.history is not None:
            self.history.clear()
            self.history.extend(state.controls)
        if self.stack is not None:
            self.stack.frames.clear()
            self.stack.frames.extend(state.frames)

    def step(self, action: int) -> tuple:
        before = self.read_history() if self.history is not None else None
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["previous_action_history"] = before
        return obs, reward, terminated, truncated, info


def for_search(env: Any) -> Any:
    if not hasattr(env, "base_env"):
        return env
    from mario_rl.environment.factory import MarioEnvironment
    from mario_rl.environment.snapshot_wrapper import SnapshotMarioEnvironment

    # Training checkpoints may resurrect the player. A search branch ends on first death.
    if isinstance(env, SnapshotMarioEnvironment):
        env = env.env
    return MarioBranch(env) if isinstance(env, MarioEnvironment) else env
