"""Level episodes over the threaded NES emulator, with one reward per decision."""

from time import perf_counter

import numpy as np
from gym_super_mario_bros import VectorSuperMarioBrosEnv
from gym_super_mario_bros.roms import decode_target
from gym_super_mario_bros.roms import rom_path
from gym_super_mario_bros.smb_game import LevelMode
from nes_py import emulator

from mario_rl.core.config import LEVEL_DISCOUNT
from mario_rl.environment.level_reward import DEATH_REWARD
from mario_rl.environment.level_reward import FINISH_REWARD
from mario_rl.environment.level_reward import SPAWN_X
from mario_rl.environment.level_reward import level_reward


class _LevelEpisodes(VectorSuperMarioBrosEnv):
    def _prewarm_snapshots(self) -> None:
        # Parallel warm-up keeps stepping ready lanes until the slowest starts.
        # _initialize_single creates a fresh snapshot lazily at the first playable frame.
        pass

    def _collect_infos(self) -> dict:
        # The fork's batched RAM cache is stale after single-lane resets.
        rows = [game.get_info() for game in self._games]
        return {key: np.asarray([row[key] for row in rows]) for key in rows[0]}

    def _initialize_single(self, idx: int, level: tuple[int, int, int]) -> None:
        super()._initialize_single(idx, level)
        game = self._games[idx]
        game.target_world, game.target_stage, game.target_area = level

    def _skip_occupied_states(self, idx: int) -> None:
        game = self._games[idx]
        while game.is_busy and not game.done:
            game.runout_prelevel_timer()
            self._frame_advance_single(idx, 0)


class ThreadedLevels:
    def __init__(
        self,
        count: int,
        mode: LevelMode,
        target: tuple[int, int] | None,
        skip: int,
        gamma: float = LEVEL_DISCOUNT,
        flag_bonus: float = FINISH_REWARD,
        death_penalty: float = DEATH_REWARD,
    ) -> None:
        if skip < 1:
            raise ValueError("Frame skip must be positive")
        self.skip = skip
        self.gamma = gamma
        self.flag_bonus = flag_bonus
        self.death_penalty = death_penalty
        self.native = getattr(emulator, "LEVEL_EPISODES", False)
        if self.native:
            world, stage, area = decode_target(target or (1, 1), False)
            self.env = emulator.VectorMarioEnv(
                rom_path(False, "vanilla"),
                count,
                level_mode=getattr(emulator.LevelMode, mode.name),
                target_world=world,
                target_stage=stage,
                target_area=area,
                auto_reset=True,
            )
            self.screen = self.env.screen_buffer()
            if self.screen.ndim == 3:
                self.screen = self.screen[None]
            self._intermediate_step = getattr(self.env, "step_unobserved", self.env.step)
        else:
            self.env = _LevelEpisodes(count, level_mode=mode, target=target, auto_reset=True)
        self.previous_x = np.full(count, SPAWN_X, dtype=np.int32)
        self.profile = False
        self.backend_seconds = 0.0

    def reset(self, **kwargs: object) -> tuple[np.ndarray, dict]:
        if self.native:
            self.env.reset()
            info = self.env.collect_info()
        else:
            self.screen, info = self.env.reset(**kwargs)
        self.previous_x[:] = info["x_pos"]
        self.start_x = self.previous_x.copy()
        self.start_time = info["time"].astype(np.int32)
        return self.screen, info

    def step(self, buttons: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        done = np.zeros(len(buttons), dtype=bool)
        flags = np.zeros_like(done)
        final = [None] * len(buttons)
        for frame in range(self.skip):
            if self.profile:
                before = perf_counter()
            if self.native:
                # After the first reset, any following frame may end the batch early.
                visible = frame == self.skip - 1 or done.any()
                step = self.env.step if visible else self._intermediate_step
                _, term, trunc, info = step(buttons)
            else:
                self.screen, _, term, trunc, info = self.env.step(buttons)
            if self.profile:
                self.backend_seconds += perf_counter() - before
            # The emulator reuses the same arrays on the next subframe, including after auto-reset.
            ended = (term | trunc) & ~done
            if ended.any():
                for i in np.flatnonzero(ended):
                    final[i] = info["final_info"][i]
                    flags[i] = final[i]["flag_get"]
                done |= ended
                if done.all():
                    break
                buttons = np.where(done, 0, buttons)

        x = info["x_pos"]
        reward = level_reward(self.previous_x, x, done, flags, self.gamma, self.flag_bonus, self.death_penalty)
        self.previous_x[:] = x
        info["flag_get"] = flags
        if done.any():
            info["final_info"] = final
            indices = np.flatnonzero(done)
            for key in ("world", "stage", "time", "x_pos", "y_pos", "life", "coins", "score"):
                info[key] = info[key].copy()
                for i in indices:
                    info[key][i] = final[i][key]
            # The returned arrays describe the last subframe, which may precede auto-reset.
            current = self.env.collect_info() if self.native else self.env._collect_infos()
            for i in indices:
                final[i]["elapsed_ticks"] = int(self.start_time[i]) - int(final[i]["time"])
                final[i]["start_x"] = int(self.start_x[i])
            self.start_time[done] = current["time"][done]
            self.previous_x[done] = current["x_pos"][done]
            self.start_x[done] = self.previous_x[done]
        return self.screen, reward.astype(np.float32), done, info

    def close(self) -> None:
        self.env.close()
