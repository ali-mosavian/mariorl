"""Button order shared by the gym wrappers, threaded PPO and FCEUmm."""

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

BUTTONS = (0, 128, 129, 130, 131, 1, 64, 32)
ACTION_NAMES = ("NOOP", "→", "→A", "→B", "→AB", "A", "←", "↓")


def movements(level: tuple[int, int] | str | None, pipes: bool | None) -> list[list[str]]:
    # 8-4 requires down. Keep the original action IDs for existing seven-action models.
    if pipes is None:
        pipes = level in (None, "sequential", "random", (8, 4))
    return [*SIMPLE_MOVEMENT, ["down"]] if pipes else SIMPLE_MOVEMENT
