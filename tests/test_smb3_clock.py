"""A slower guaranteed exit used to suppress every other choice, regardless of the bonus."""

import os
import random

import pytest

from smb3.game import Console
from smb3.observation import Scene
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.search import Node
from smb3.search import Rollouts
from smb3.traces import Trace


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
@pytest.mark.parametrize(("ranked", "expected"), [(False, 0.84), (True, 0.97)])
def test_first_win_discarded_a_faster_win_in_the_same_search(ranked: bool, expected: float) -> None:
    game = Console()
    boot(game)
    course, _ = enter(game)
    root = Node(game.save(), Scene.read(game), 0)
    scores = iter([0.84, 0.97, 0.87])

    class Race(Rollouts):
        rank_wins = ranked

        def visit(self, root: Node, leaf: Node) -> tuple[float, bool, bool]:
            leaf.estimate = next(scores)
            return leaf.estimate, True, False

    simulation = Race(game, course, random.Random(17), Trace(), None, None)
    chosen, _, _, _ = game.planner.plan(False, root, simulation, 3, 0)
    assert chosen.estimate == expected


def test_a_quicker_win_raises_the_value_target_without_paying_for_early_deaths() -> None:
    from mario_rl.outcomes import Result
    from smb3.rewards import TimeBonus

    clock = TimeBonus(300, 0.001)
    assert clock.reward(Result.WIN, 280) == pytest.approx(1.28)
    assert (
        clock.target(Result.CUTOFF, 0.95, 300) < clock.target(Result.WIN, 0, 0) < clock.target(Result.WIN, 0, 280) <= 1
    )
    assert clock.target(Result.WIN, 0, 280) > clock.target(Result.WIN, 0, 279)
    clock.stopped = 300
    for result in (Result.DEATH, Result.CUTOFF, Result.STALL):
        row = clock.report(result)
        assert row["time_left"] is None and row["time_bonus"] == 0 and row["reward"] <= 0
    with pytest.raises(ValueError):
        clock.reward(Result.WIN, None)


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_clock_is_read_on_the_winning_branch_before_the_rendered_map_transition() -> None:
    from mario_rl.outcomes import Result
    from smb3.collect import Start
    from smb3.collect import Trial
    from smb3.collect import collect
    from smb3.rewards import timer
    from smb3.traces import Archive

    game = Console()
    boot(game)
    course, _ = enter(game)
    assert timer(game.ram) == 300
    start = Start(course, game.save().tobytes())
    row, blob = collect(start, Trial(0, 42, 0, time_bonus=0.001), None)
    archive = Archive.unpack(blob)
    archive.check(row)
    assert row["result"] == "WIN" and row["transition"] > 0
    assert 0 < row["time_left"] < row["start_time"]
    assert row["reward"] == pytest.approx(1.0 + row["time_left"] * 0.001)
    visits = archive.visits
    wins = visits["score"][visits["outcome"] == Result.WIN]
    assert len(wins) and max(wins) == pytest.approx(row["reward"] / 1.3)
