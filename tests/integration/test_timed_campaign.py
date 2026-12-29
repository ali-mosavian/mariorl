"""Title delays sent a winning policy to 1-4 on the wrong frame. Check real opening controls."""

from pathlib import Path
import pytest
from mario_rl.environment.fceumm import FRAME_SKIP, LEVELS, enter_level, power_on
from mario_rl.mcts.rollout import roll, decode, End
from mario_rl.training.recovery_eval import read
from scripts.evaluate_timed_campaign import Launch, begin

FIXTURE = Path(__file__).parents[1] / "fixtures/title-opening.json"


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_title_delay_no_longer_moves_castle_entry_away_from_the_training_phase(index: int) -> None:
    data = read(FIXTURE)
    launch = Launch.parse(data["rules"])
    record = data["games"][index]
    env = power_on()
    elapsed = 0
    observed = []
    expected = []
    for i, (wait, trace) in enumerate(record["launches"]):
        level = LEVELS[i]
        elapsed += enter_level(env, level, True, title_wait=record["wait"])
        n, first = begin(env, level, launch)
        plan = decode(trace)
        observed.append((n, first))
        expected.append((wait, plan[:1] if i == 0 else b""))
        r = roll(None, level, [env], len(plan), overrides=[plan], render=True)[0]
        assert r["outcome"] == End.WIN
        elapsed += n * FRAME_SKIP + r["frames"] + r["ending_frames"]
    elapsed += enter_level(env, (1, 4), True)
    assert elapsed == record["target"]
    assert observed == expected


@pytest.mark.parametrize("key", ["", "0g", "00", "1" * 16])
def test_unmatchable_launch_signature_is_rejected_before_an_indefinite_wait(key: str) -> None:
    cfg = read(FIXTURE)["rules"]
    cfg["cues"]["0"] = [key]
    with pytest.raises(ValueError):
        Launch.parse(cfg)


@pytest.mark.parametrize(("delay", "expected"), [(80, 5649), (26, 5595), (100, 5667)])
def test_identical_release_signal_after_a_different_wait_broke_the_castle_arrival(delay: int, expected: int) -> None:
    launch = Launch.parse(read(FIXTURE.with_name("phase-opening.json")))
    known = read(FIXTURE)["games"][0]
    env = power_on()
    elapsed = 0
    for i, (_, trace) in enumerate(known["launches"]):
        level = LEVELS[i]
        elapsed += enter_level(env, level, True, title_wait=delay)
        plan = decode(trace)
        if i == 0:
            plan = bytes(159) + plan
        if i == 2:
            assert elapsed == expected
            count, _ = begin(env, level, launch)
            elapsed += count * FRAME_SKIP
        game = roll(None, level, [env], len(plan), overrides=[plan], render=True)[0]
        assert game["outcome"] == End.WIN
        elapsed += game["frames"] + game["ending_frames"]
    assert elapsed + enter_level(env, (1, 4), True) == known["target"]


@pytest.mark.parametrize("index", [0, 1])
def test_new_launch_options_must_preserve_existing_wins(index: int) -> None:
    launch = Launch.parse(read(FIXTURE.with_name("phase-opening.json")))
    known = read(FIXTURE)["games"][index]
    env = power_on()
    for i, (wait, trace) in enumerate(known["launches"]):
        level = LEVELS[i]
        enter_level(env, level, True, title_wait=known["wait"])
        actual, _ = begin(env, level, launch)
        assert actual == wait
        plan = decode(trace)
        assert roll(None, level, [env], len(plan), overrides=[plan], render=True)[0]["outcome"] == End.WIN


@pytest.mark.parametrize("wait", [-1, 176, 3.5])
def test_unreachable_launch_counts_cannot_silently_block_a_valid_cue(wait: float) -> None:
    data = read(FIXTURE.with_name("phase-opening.json"))
    data["waits"][next(iter(data["waits"]))] = [wait]
    with pytest.raises(ValueError, match="interval"):
        Launch.parse(data)


@pytest.mark.parametrize(("delay", "elapsed"), [(374, 1547), (448, 1619)])
def test_demo_death_before_start_no_longer_aborts_an_entire_title_sweep(
    delay: int, elapsed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import evaluate_timed_campaign as timing

    monkeypatch.setattr(timing, "load_pair", lambda *args: (None, None))
    cfg = {"parent": "", "checkpoint": "", "launch": read(FIXTURE)["rules"]}
    result = timing.play((FIXTURE, FIXTURE.parent, cfg, delay))
    assert result["wait"] == delay and result["elapsed"] == elapsed
    assert result["stages"] == [] and result["wins"] == 0
    assert result["outcome"] == "start_ignored"


def test_last_valid_start_before_demo_still_reaches_real_player_control() -> None:
    env = power_on()
    assert enter_level(env, LEVELS[0], True, title_wait=373) == 587
    assert (env.ram_buffer()[0x770], env.x_pos, env.time) == (1, 40, 400)
