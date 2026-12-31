"""Compare native search against ordinary FCS saves and the training encoder on actual races."""

import json
import os
import random
from pathlib import Path

import mario_single_env as native
import numpy as np
import pytest
import torch

from excitebike.benchmark import measure
from excitebike.game import CLEAN_BONUS
from excitebike.game import SLOWDOWN
from excitebike.game import Game
from excitebike.game import Race
from excitebike.game import buttons
from excitebike.game import rom_path
from excitebike.game import start
from excitebike.policy import observe
from excitebike.search import HORIZON
from excitebike.targets import race_context
from excitebike.transitions import run_segment
from excitebike.value_search import DEPTH
from excitebike.value_search import actor

pytestmark = pytest.mark.skipif(not os.getenv("EXCITEBIKE_ROM"), reason="requires Excitebike")


@pytest.mark.parametrize(("mode", "track"), [("A", 1), ("B", 4)])
def test_packed_rollouts_keep_the_reference_state_and_count_every_intermediate_slowdown(mode: str, track: int) -> None:
    env = start(mode, track, 11)
    sim = Game(rom_path())
    reference = Game(rom_path())
    race = Race(env)
    rng = random.Random(44)
    for _ in range(80):
        snapshot = env.search_state()
        full = env.save_state().tobytes()
        assert len(snapshot) < len(full)
        for _ in range(3):
            pad = buttons((1 + rng.randrange(2), rng.randrange(9)))[:4]
            a = run_segment(reference, full, pad)
            b = run_segment(sim, snapshot, pad)
            assert (a.clean, a.drops, a.frames, a.rank) == (b.clean, b.drops, b.frames, b.rank)
            np.testing.assert_array_equal(a.ram, b.ram)
            assert a.state == sim.save_state().tobytes()
            assert b.state == reference.search_state()
        race.play(buttons((2, rng.randrange(9))))
    with pytest.raises(ValueError):
        sim.bike_segment(snapshot[:-1], b"\0", SLOWDOWN)


def test_skipping_rgb_copy_leaves_rendering_and_frame_counts_intact() -> None:
    counter = np.zeros(4, np.uint64)
    native.measure(counter)
    try:
        display = start("B", 2, render=True)
        replay = start("B", 2, render=True, capture_rgb=False)
        for pad in buttons((2, 1)):
            display.step_raw_render(pad)
            replay.step_raw_render(pad)
        assert counter[0] == counter[1] > 0
        assert np.any(display.screen_buffer())
        assert not np.any(replay.screen_buffer())
        np.testing.assert_array_equal(display.save_state(), replay.save_state())
    finally:
        native.measure(np.zeros(4, np.uint64))


def observations() -> np.ndarray:
    race = Race(start("B", 5, 23))
    rows = []
    for i in range(96):
        race.play(buttons((1 + i % 2, i % 9)))
        rows.append(race.ram.copy())
    return np.stack(rows)


@pytest.mark.parametrize("course", [True, False])
def test_native_rider_traffic_road_and_clock_match_the_training_encoder(course: bool) -> None:
    ram = observations()
    expected = (*observe(ram, course=course), race_context(ram))
    for raw, tensor in zip(native.bike_inputs(ram, course), expected, strict=True):
        assert raw.shape == tuple(tensor.shape)
        assert raw.dtype == tensor.numpy().dtype
        assert raw.tobytes() == tensor.numpy().tobytes()


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")
@torch.inference_mode()
def test_singleton_cache_does_not_replace_a_batched_value_with_another_rounding() -> None:
    model = actor(Path(os.environ["EXCITEBIKE_ACTOR"]))
    ram = observations()
    for n in (1, 9, 1, 2, 7, 5, 3, 8, 4, 6):
        group = ram[:n]
        features = model.policy.features(*model.policy.inputs(group))
        leaf = torch.cat((features, race_context(group), torch.full((n, 1), DEPTH / HORIZON)), 1)
        expected = model.prediction.value(leaf).flatten().clamp(-1, 1 + CLEAN_BONUS)
        assert expected.tolist() == model.values(list(group))


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")
def test_benchmark_excludes_simulated_frames_and_refuses_a_previously_collected_round(tmp_path: Path) -> None:
    actor_path = Path(os.environ["EXCITEBIKE_ACTOR"])
    out = tmp_path / "bench"
    result = measure(out, actor_path, frames=1, workers=1, seed=10001)
    assert result == json.loads((out / "throughput.json").read_bytes())
    assert result["seconds"] > result["collection_seconds"] > 0
    assert result["live_fps"] == 1 / result["seconds"]
    assert result["native_frames"] > result["rendered_frames"] > result["live_frames"] == 1
    assert result["simulations"] == 16
    with pytest.raises(FileExistsError):
        measure(out, actor_path, frames=1, workers=1, seed=10001)
