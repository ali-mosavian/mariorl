"""Compare native search against ordinary FCS saves and the training encoder on actual races."""

import hashlib
import json
import os
import random
from pathlib import Path

import mario_single_env as native
import numpy as np
import pytest
import torch

from excitebike.benchmark import measure
from excitebike.checkpoint import MappedActor
from excitebike.checkpoint import shared_actor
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
    # Captured with the original NumPy training encoder on this B5 replay.
    rider = (
        "32b89c2c9d5895bbbe08c6e11cdcd67c0ffe968b56b049891d1ea0a8d93bbd73"
        if course
        else "15554f2e94c47eaedd95f4013f74a16a173a03fbe6e2afec314643d6135b0cef"
    )
    expected = (
        ((96, 76 + course), np.float32, rider),
        ((96, 3, 24), np.int64, "6757463812c61bd0b7782832ac528e2e1dd1e24e52359e34d2182e02454575ee"),
        ((96, 6), np.float32, "744dff9fe563ec234c2bfa90732c16fa74394d03a520de2153351d48f9ba2cab"),
    )
    training = (*observe(ram, course=course), race_context(ram))
    for raw, tensor, (shape, dtype, digest) in zip(native.bike_inputs(ram, course), training, expected, strict=True):
        assert raw.shape == tuple(tensor.shape) == shape
        assert raw.dtype == tensor.numpy().dtype == dtype
        assert raw.tobytes() == tensor.numpy().tobytes()
        assert hashlib.sha256(raw.tobytes()).hexdigest() == digest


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


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_ACTOR"), reason="requires the search actor")
@torch.inference_mode()
def test_worker_weight_alignment_does_not_change_the_search_or_advance_the_learners_rng() -> None:
    source = Path(os.environ["EXCITEBIKE_ACTOR"])
    plain = actor(source)
    states = observations()
    rng = torch.get_rng_state()
    with shared_actor(source) as checkpoint:
        assert torch.equal(rng, torch.get_rng_state())
        actor.cache_clear()
        mapped = actor(checkpoint)
        for state in states:
            ram = state[None]
            expected = plain.continuation(*plain.inputs(ram)).item()
            assert mapped.batch(ram) == [expected]
        for batch in (states[:9], states[-3:]):
            assert mapped.batch(batch) == plain.batch(batch)
            pad, steering = mapped.prior(batch[0])
            ref_pad, ref_steering = plain.prior(batch[0])
            assert pad == ref_pad
            np.testing.assert_array_equal(steering, ref_steering)
    if isinstance(checkpoint, MappedActor):
        assert not checkpoint.path.exists()


@pytest.mark.skipif(not hasattr(native, "Matvec"), reason="requires packed CPU inference")
def test_packed_inference_rejects_mismatched_matrix_and_result_sizes() -> None:
    block = native.Matvec.block
    weights = np.zeros((1, 5, block), np.float32)
    bias = np.zeros(block, np.float32)
    with pytest.raises(ValueError):
        native.Matvec(weights[:, :, :1].copy(), bias)
    layer = native.Matvec(weights, bias)
    with pytest.raises(ValueError):
        layer.run(np.zeros(4, np.float32), bias)
    with pytest.raises(ValueError):
        layer.run(np.zeros(5, np.float32), bias[1:])
