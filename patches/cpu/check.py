"""Run with build/cpu-run-*/run -m pytest -q --import-mode=importlib patches/cpu/check.py."""

from __future__ import annotations

import ctypes
import subprocess
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mario_single_env
import numpy as np
import pytest
from gym_super_mario_bros.roms import rom_path


def test_headless_ppu_skip_killed_a_winning_7_1_run_at_decision_222() -> None:
    # Recorded win from 7-1-04.json, seed 1842. PPU frame skipping changed a later collision.
    controls = (
        "333344444444443444444444333333344444333355555344444433333333333334444441111553333333323334444"
        "444444355555333334444444444444344444444444433333333333333311111144444444443333355533334443333"
        "344444444044443333333333334444443444444444433333444444433332233334444444444443344444444444443"
        "334444555566644444443334444444444444333322223333344444444444443334443333333333333333333333333"
        "333334444444444434444433333333333444444444455333333333333444444433344444444333333333333333333"
        "33333333334444443333333533333333334444445555553444"
    )
    buttons = (0, 128, 129, 130, 131, 1, 64, 32)
    full = mario_single_env.MarioSingleEnv(rom_path(False, "vanilla"))
    fast = mario_single_env.MarioSingleEnv(rom_path(False, "vanilla"))
    for game in (full, fast):
        game.reset(7, 1)
    for decision, action in enumerate("0" + controls):
        for frame in range(4):
            full.step_raw_render(buttons[int(action)])
            fast.step_raw(buttons[int(action)])
            assert fast.ram_buffer().tobytes() == full.ram_buffer().tobytes(), (decision, frame)
            if full.flag_get:
                break
        if full.flag_get:
            break
    assert decision == len(controls) and full.flag_get and fast.flag_get and not fast.is_dying


def test_idle_workers_used_a_core_each() -> None:
    from nes_py import emulator

    with closing(emulator.VectorEmulator(rom_path(False, "vanilla"), 2)) as vec:
        start = time.process_time()
        time.sleep(0.15)
        assert time.process_time() - start < 0.035
        vec.reset()
        vec.step(np.array([8, 0], dtype=np.uint8))
        vec.step_single(0, 0)
        vec.load_state(1, vec.dump_state(0))
        vec.step(np.array([128, 128], dtype=np.uint8))
        np.testing.assert_array_equal(vec.memory_buffer(0), vec.memory_buffer(1))
        assert [row["calls"] for row in vec.get_worker_timing_stats()] == [2, 2]
        vec.close()


def test_intermediate_frames_keep_sprite_hits_and_terminal_pixels() -> None:
    from nes_py import emulator

    rom = rom_path(False, "vanilla")

    with closing(emulator.VectorMarioEnv(rom, 2)) as full, closing(emulator.VectorMarioEnv(rom, 2)) as fast:
        full.reset()
        fast.reset()
        deaths = 0
        suppressed = 0
        for i in range(260):
            buttons = np.array([128 if i >= 7 else 0, 131 if i % 48 < 32 else 130], dtype=np.uint8)
            hidden = i % 4 != 0
            before = fast.screen_buffer().copy()
            gold = full.step(buttons)
            trial = fast.step_unobserved(buttons) if hidden else fast.step(buttons)
            for x, y in zip(gold[:3], trial[:3], strict=True):
                np.testing.assert_array_equal(x, y)
            assert gold[3].keys() == trial[3].keys()
            for key, value in gold[3].items():
                if key == "final_observation":
                    for lane in np.flatnonzero(gold[1]):
                        np.testing.assert_array_equal(value[lane], trial[3][key][lane])
                        deaths += int(hidden)
                else:
                    np.testing.assert_array_equal(value, trial[3][key])
            if not hidden:
                np.testing.assert_array_equal(full.screen_buffer(), fast.screen_buffer())
            elif not gold[1].any():
                suppressed += int(not np.array_equal(full.screen_buffer(), before))
                np.testing.assert_array_equal(fast.screen_buffer(), before)
        assert deaths > 0 and suppressed > 50


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    core = Path(mario_single_env.__file__).resolve().parents[1] / "libretro-fceumm/src"
    includes = (
        core,
        core / "drivers/libretro",
        core / "drivers/libretro/libretro-common/include",
        core / "input",
        core / "boards",
    )
    library = tmp_path_factory.mktemp("fceumm") / "probe.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-O2",
            "-fPIC",
            "-shared",
            "-DPATH_MAX=1024",
            "-DFCEU_VERSION_NUMERIC=9813",
            *(f"-I{path}" for path in includes),
            Path(__file__).with_name("probe.c"),
            "-o",
            library,
        ],
        check=True,
    )
    native = ctypes.CDLL(str(library))
    native.watch.argtypes = [ctypes.c_void_p, ctypes.c_int]
    native.begin_probe.argtypes = [ctypes.c_void_p]
    native.begin_probe.restype = None
    native.end_probe.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
    native.end_probe.restype = None
    native.start_dmc.argtypes = [ctypes.c_void_p]
    native.start_dmc.restype = None
    native.dmc_result.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    native.dmc_result.restype = None
    native.arm_beam_test.argtypes = [ctypes.c_void_p]
    native.arm_beam_test.restype = None
    native.beam_result.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
    native.beam_result.restype = None
    return native


def inspect_frame(probe: ctypes.CDLL, env: mario_single_env.MarioSingleEnv, button: int, render: bool) -> list[int]:
    ptr = env.ram_buffer().ctypes.data
    out = (ctypes.c_uint64 * 14)()
    probe.begin_probe(ptr)
    (env.step_raw_render if render else env.step_raw)(button)
    probe.end_probe(ptr, out)
    return list(out)


def test_fceumm_rebuild_reversed_the_pinned_core_patches() -> None:
    root = Path(__file__).resolve().parents[2]
    built = Path(mario_single_env.__file__).resolve().parents[1] / "libretro-fceumm"
    core = "vendor/libretro-fceumm"
    pin = subprocess.check_output(["git", "rev-parse", f":{core}"], cwd=root, text=True).strip()
    subprocess.run(
        ["git", f"--work-tree={built}", "diff", "--exit-code", pin, "--", "Makefile.common", "src"],
        cwd=root / core,
        check=True,
    )


def test_fceumm_mixed_799_discarded_samples_per_frame(probe: ctypes.CDLL) -> None:
    env = mario_single_env.MarioSingleEnv(rom_path(False, "vanilla"))
    env.reset(1, 1)
    assert [inspect_frame(probe, env, 130, draw)[0] for draw in (False, True)] == [0, 0]


def test_fceumm_muting_audio_keeps_dmc_dma_and_both_irq_edges(probe: ctypes.CDLL) -> None:
    env = mario_single_env.MarioSingleEnv(rom_path(False, "vanilla"))
    env.reset(1, 1)
    ptr = env.ram_buffer().ctypes.data
    probe.start_dmc(ptr)
    env.step_raw(0)
    env.step_raw(0)
    result = (ctypes.c_uint32 * 5)()
    probe.dmc_result(ptr, result)
    # Both original 48 kHz builds saw the same IRQ edges, 17-byte transfer and elapsed cycles.
    assert list(result) == [6763, 29831, 0x4011, 0, 59561]


def test_fceumm_partial_scroll_updates_preserve_the_beam_across_nametable_wraps(probe: ctypes.CDLL) -> None:
    for draw in (True, False):
        env = mario_single_env.MarioSingleEnv(rom_path(False, "vanilla"))
        env.reset(1, 1)
        for _ in range(90):
            env.step_raw(0x82)
        probe.arm_beam_test(env.ram_buffer().ctypes.data)
        (env.step_raw_render if draw else env.step_raw)(0)
        data = (ctypes.c_uint64 * 3)()
        probe.beam_result(data)
        # Read count, reads reporting a hit and register trace from the original full PPU.
        assert list(data) == [6_335_360, 119_759, 3230526248562362355]


def test_fceumm_action_repeats_keep_rewards_without_drawing_hidden_frames(probe: ctypes.CDLL) -> None:
    full, fast = (mario_single_env.MarioSingleEnv(rom_path(False, "vanilla")) for _ in range(2))
    for env in (full, fast):
        env.reset(1, 1)
    for i in range(65):
        action = 4 if i < 16 or i % 12 < 9 else 3
        ptr = fast.ram_buffer().ctypes.data
        probe.begin_probe(ptr)
        assert fast.step(action, 4) == full.step_render(action, 4)
        counts = (ctypes.c_uint64 * 14)()
        probe.end_probe(ptr, counts)
        assert counts[0] == counts[2] == 0
        assert fast.ram_buffer().tobytes() == full.ram_buffer().tobytes()


@pytest.mark.parametrize("observer", [0, 1, 2], ids=["gamepad", "scanline", "ppu_bus"])
def test_fceumm_headless_drew_240_lines_but_skipping_the_beam_changed_sprite_hits(
    probe: ctypes.CDLL, observer: int
) -> None:
    full, fast = (mario_single_env.MarioSingleEnv(rom_path(False, "vanilla")) for _ in range(2))
    for env in (full, fast):
        env.reset(1, 1)
        assert probe.watch(env.ram_buffer().ctypes.data, observer) == 0
    hits = reads = 0
    for i in range(260):
        button = 131 if i % 51 < 36 else 130
        expected = inspect_frame(probe, full, button, True)
        draw = i % 4 == 3
        actual = inspect_frame(probe, fast, button, draw)
        assert actual[3:] == expected[3:], i
        assert fast.ram_buffer().tobytes() == full.ram_buffer().tobytes(), i
        assert expected[1:3] == [256 * 240] * 2
        if observer or draw:
            assert actual[1:3] == expected[1:3]
        else:
            assert actual[1] <= 16 * 256 and actual[2] == 0, actual[:3]
        if draw:
            np.testing.assert_array_equal(full.screen_buffer(), fast.screen_buffer())
        hits += actual[3]
        reads += actual[5]
    assert hits > 0 and bool(reads) == bool(observer)


def test_fceumm_mmc3_snapshots_crashed_or_lost_the_irq_counter(probe: ctypes.CDLL) -> None:
    import nes_py

    candidates = (
        Path(nes_py.__file__).resolve().parent,
        Path(__file__).resolve().parents[2] / "vendor/nes-py/nes_py",
    )
    for base in candidates:
        rom = base / "tests/games/super-mario-bros-3.nes"
        if rom.is_file():
            break
    else:
        pytest.skip("MMC3 fixture unavailable")
    full, fast = (mario_single_env.MarioSingleEnv(str(rom)) for _ in range(2))
    for env in (full, fast):
        assert probe.watch(env.ram_buffer().ctypes.data, False) == 4
    irqs = 0
    for i in range(900):
        expected = inspect_frame(probe, full, 0, True)
        actual = inspect_frame(probe, fast, 0, False)
        assert actual[1:] == expected[1:], i
        assert fast.ram_buffer().tobytes() == full.ram_buffer().tobytes(), i
        irqs += actual[4]
    assert irqs > 0
    state = fast.save_state()
    for tag in (b"IRQR", b"IRQC", b"IRQL", b"IRQA"):
        assert tag in state.tobytes()
    for _ in range(23):
        fast.step_raw(0)
    fast.load_state(state)
    for i in range(64):
        expected = inspect_frame(probe, full, 0, True)
        actual = inspect_frame(probe, fast, 0, False)
        assert actual[1:] == expected[1:], i
        assert fast.ram_buffer().tobytes() == full.ram_buffer().tobytes(), i


def test_replay_discarded_an_image_after_every_action() -> None:
    from scripts.muzero_mcts import MuZeroMCTS

    for capture, terminal in [(False, False), (True, False), (True, True)]:
        env = Mock()
        env.step_action_render.side_effect = AssertionError("replay drew a discarded frame")
        env.step_action.side_effect = [(1, False, False, 41), (2, terminal, terminal, 42), (3, False, False, 43)]
        env.capture_single_frame.return_value = np.full((3, 5, 5), 14, dtype=np.uint8)
        obj = SimpleNamespace(env=env, cfg=SimpleNamespace(frame_stack=2, discount=0.5), total_env_steps=0)
        rewards, dones, total, done, win, end, child, _ = MuZeroMCTS._replay_child_chunk(obj, [1, 2, 3], capture)
        assert env.capture_single_frame.call_count == int(capture or terminal)
        assert obj.total_env_steps == (2 if terminal else 3)
        assert (total, done, win) == (2 if terminal else 2.75, terminal, terminal)
        np.testing.assert_array_equal(rewards, [1, 2, 0 if terminal else 3])
        np.testing.assert_array_equal(dones, [0, terminal, terminal])
        assert (end is not None) == terminal
        assert (child is not None) == (capture and not terminal)
