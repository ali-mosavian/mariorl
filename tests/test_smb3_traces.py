"""A cached simulation and an abandoned line must both contribute training examples."""

import os
import random

import pytest

from mario_rl.outcomes import Result
from smb3.game import BUTTONS
from smb3.game import FRAME_SKIP
from smb3.game import RUN
from smb3.game import Console
from smb3.observation import INPUTS
from smb3.observation import observe
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.search import plan
from smb3.traces import Archive
from smb3.traces import Trace
from smb3.traces import record


def test_repeated_visits_include_each_step_of_the_shared_prefix_and_the_losing_branch() -> None:
    trace = Trace()

    def add(parent: int, inputs: list[int]) -> int:
        samples = bytearray()
        for pad in inputs:
            record(samples, bytes(INPUTS), pad, FRAME_SKIP)
        return trace.edge(parent, samples)

    prefix = add(-1, [1, 2])
    victory = add(prefix, [3, 4])
    loss = add(prefix, [5])
    stall = add(-1, [6])
    trace.visit(victory, Result.WIN, 1)
    trace.visit(loss, Result.DEATH, -1)
    trace.visit(loss, Result.DEATH, -1)
    trace.visit(stall, Result.STALL, 0)
    data = Archive.unpack(trace.archive(b"").pack())
    step, visit = data.paths()
    assert [data.steps["pad"][step[visit == i]].tolist() for i in range(4)] == [
        [1, 2, 3, 4],
        [1, 2, 5],
        [1, 2, 5],
        [6],
    ]
    assert len(data.steps) == 6
    assert len(step) == 11


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_every_guided_rollout_replays_from_the_root_with_the_same_observations_and_leaf() -> None:
    game = Console()
    boot(game)
    course, _ = enter(game)
    game.hold(RUN, 48)
    root = game.save()
    trace = Trace()

    class AlwaysRun:
        def action(self, state: bytes) -> int:
            return RUN

        def value(self, state: bytes) -> float:
            return 0.6

    plan(game, course, RUN, random.Random(12), trace, AlwaysRun())
    data = Archive.unpack(trace.archive(b"").pack())
    step, visit = data.paths()
    assert len(data.visits) == 16
    assert trace.counts["DEATH"] > 0
    assert trace.counts["values"] > 0
    assert trace.counts["explore"] > 0
    assert trace.counts["policy"] > 0
    for i in range(len(data.visits)):
        game.restore(root)
        previous = RUN
        for row in data.steps[step[visit == i]]:
            assert observe(game, previous) == row["state"].tobytes()
            previous = int(row["pad"])
            assert previous in BUTTONS
            assert game.hold(previous, FRAME_SKIP) == row["frames"]


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_replanning_discarded_the_only_safe_continuation_when_the_policy_ran_into_an_enemy() -> None:
    game = Console()
    boot(game)
    course, _ = enter(game)
    from smb3.moves import CHUNK
    from smb3.search import DEPTH

    horizon = DEPTH * CHUNK * FRAME_SKIP
    game.hold(RUN, 64)
    checkpoint = game.save()
    assert game.hold(RUN, horizon) < horizon
    game.restore(checkpoint)

    class Runner:
        def action(self, state: bytes) -> int:
            return RUN

        def value(self, state: bytes) -> float:
            return 0.0

    trace = Trace()
    choice = plan(game, course, RUN, random.Random(42), trace, Runner(), 32)
    assert choice.safe
    game.restore(checkpoint)
    game.replay(choice.pads)
    assert len(choice.pads) == horizon and not game.signal()
    assert game.save().tobytes() == choice.snapshot.tobytes()


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_short_safe_wait_was_overridden_before_a_winning_policy_could_move() -> None:
    from smb3.moves import CHUNK
    from smb3.search import DEPTH

    class Wait:
        def action(self, state: bytes) -> int:
            return 0

        def value(self, state: bytes) -> float:
            return 0.0

    game = Console()
    boot(game)
    course, _ = enter(game)
    step = CHUNK * FRAME_SKIP
    assert game.hold(0, DEPTH * step) == DEPTH * step
    choice = plan(game, course, 0, random.Random(42), Trace(), Wait(), stalled=DEPTH)
    assert choice.safe and choice.pads == bytes(step)

    from smb3.search import STALL_LIMIT

    game.restore(choice.snapshot)
    trace = Trace()
    repair = plan(game, course, 0, random.Random(42), trace, Wait(), stalled=STALL_LIMIT - DEPTH)
    assert repair.safe and any(repair.pads)
    assert trace.counts["repairs"] == 1
