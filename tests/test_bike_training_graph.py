"""Check graph replay against training on recorded, uneven MCTS batches."""

import os
from collections import Counter
from pathlib import Path

import pytest
import torch

from excitebike import improve
from excitebike.policy import Policy
from excitebike.targets import samples


@pytest.mark.skipif(not os.getenv("EXCITEBIKE_DATA"), reason="requires recorded track tiles")
def test_narrow_tile_indices_preserve_repeated_embedding_gradients() -> None:
    demo = Path(os.environ["EXCITEBIKE_DATA"]) / "demos" / "B5-20-challenge.npz"
    data = samples([demo], "cpu")
    obs = data.branches[:4096, 0].long()
    x, tiles = data.inputs(obs)
    assert tiles.dtype == torch.int32
    net = Policy()
    expected = net.features(data.x[obs], data.tiles[obs].long())
    actual = net.features(x, tiles)
    assert torch.equal(actual, expected)
    grad = torch.autograd.grad(actual.sum(), net.tiles.weight)[0]
    assert torch.equal(grad, torch.autograd.grad(expected.sum(), net.tiles.weight)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.skipif(
    not os.getenv("EXCITEBIKE_ROUND") or not os.getenv("EXCITEBIKE_ACTOR"), reason="requires self-play and its actor"
)
def test_revisiting_a_batch_shape_keeps_the_same_gradients_and_random_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Path(os.environ["EXCITEBIKE_ROUND"])
    actor = Path(os.environ["EXCITEBIKE_ACTOR"])
    paths = sorted((source / "demos").glob("*.npz"))[:4]
    data = samples(paths, "cuda", course=True, recovery=True)
    assert len(data.alternatives)
    obs = data.expert[:16, 0]
    starts = data.x[obs], data.tiles[obs].long(), data.expert[:16, 1:]
    monkeypatch.setattr(improve, "BRANCH_BATCH", 256)
    with monkeypatch.context() as eager:
        eager.setattr(improve, "MIN_GRAPH_STEPS", 1_000_000)
        expected = improve.improve(actor, tmp_path / "eager", data, data, 42, starts)

    replays = Counter()
    replay = torch.cuda.CUDAGraph.replay

    def track(graph: torch.cuda.CUDAGraph) -> None:
        replays[id(graph)] += 1
        replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", track)
    result = improve.improve(actor, tmp_path / "cuda", data, data, 42, starts)
    assert len(replays) > 1 and replays.total() > 0.9 * (result["updates"] - result["standard_updates"])
    assert result == expected
    for name in ("before-standard.pt", "policy.pt", "prediction.pt"):
        assert (tmp_path / "cuda" / name).read_bytes() == (tmp_path / "eager" / name).read_bytes()
