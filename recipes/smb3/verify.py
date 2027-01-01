"""Audit one greedy checkpoint in rendered play with search disabled, twice in opposite course orders."""

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.collect import Start
from smb3.evaluate import continuous
from smb3.evaluate import greedy
from smb3.game import FRAME_SKIP
from smb3.game import Console
from smb3.game import rom_path
from smb3.policy import actor


def from_power(model: Path, interpreter: bool) -> dict:
    game = Console(render=True)
    assert bool(game.env.jit_active) != interpreter
    game.planner = None
    pad_stream = bytearray()
    step = game.step

    def advance(pad: int) -> None:
        pad_stream.append(pad)
        step(pad)

    def forbid(*args: object) -> None:
        raise AssertionError("A continuous campaign attempted to save or restore the game")

    game.step = advance
    game.save = game.restore = forbid
    with patch("smb3.evaluate.Console", return_value=game) as factory:
        result = continuous(model)
        factory.assert_called_once_with(render=True)
    assert result["completed"] and len(pad_stream) == result["frames"]
    return dict(result, actions_sha256=hashlib.sha256(pad_stream).hexdigest())


def play(model: Path, start: Start, limit: int, interpreter: bool) -> dict:
    game = Console(render=True)
    assert bool(game.env.jit_active) != interpreter
    game.load(start.state)
    game.planner = None
    policy = actor(model)
    controls = bytearray()

    class Recorder:
        def action(self, state: bytes) -> int:
            pad = policy.action(state)
            controls.append(pad)
            return pad

    row = greedy(game, start.course, Recorder(), limit=limit)
    assert len(controls) == (row["frames"] + FRAME_SKIP - 1) // FRAME_SKIP
    return dict(row, action_digest=hashlib.sha256(controls).hexdigest(), decisions=len(controls))


def decisions_for(rows: list[dict]) -> list[dict]:
    return [dict(course=r["course"], decisions=r.pop("decisions"), sha256=r.pop("action_digest")) for r in rows]


def main() -> None:
    folder = Path(sys.argv[1])
    out = Path(sys.argv[2])
    interpreter = bool(int(sys.argv[4]))
    workers = int(sys.argv[3])
    out.mkdir()
    model = folder / "policy.pt"
    fingerprint = hashlib.sha256(model.read_bytes()).hexdigest()
    assert fingerprint == json.loads((folder / "feedback.json").read_bytes())["sha256"]
    config = json.loads((folder / "config.json").read_text())
    reference = json.loads((folder / "zero.json").read_text())
    catalog = json.loads((folder / "catalog.json").read_text())
    run = Run(out, workers, rom_path, monitor=True)
    try:
        levels = starts(render=True)
        assert [(s.course.name, s.digest) for s in levels] == [(c["name"], c["digest"]) for c in catalog]
        checks = []
        expected = None
        for i in range(2):
            with run.stage("Rendered single network"):
                trials = levels[::-1] if i else levels
                batch = [(model, s, config["limit"], interpreter) for s in trials]
                rows = run.map(play, batch)
                if i:
                    rows.reverse()
                decisions = decisions_for(rows)
                if expected is None:
                    expected = decisions
                    write_json(out / "decisions.json", decisions)
                assert decisions == expected == json.loads((folder / "decisions.json").read_bytes())
                write_json(out / f"audit-{i}.json", rows)
                wins = sum(r["result"] == "WIN" for r in rows)
                diff = [r["course"] for r, old in zip(rows, reference, strict=True) if r != old]
                print("Greedy", wins, "/", len(rows), "Differences", diff, flush=True)
                checks.append({"wins": wins, "different": diff, "trials": len(rows)})
        with run.stage("One life from power-on"):
            result = from_power(model, interpreter)
            write_json(out / "campaign.json", result)
            print("Power-on", result["reached"], len(result["courses"]), result["frames"], flush=True)
            assert all(r["result"] == "WIN" for r in result["courses"])
            assert result == json.loads((folder / "power-on.json").read_bytes())
        assert hashlib.sha256(model.read_bytes()).hexdigest() == fingerprint
        assert run.meter[0] == run.meter[1]
        write_json(
            out / "summary.json",
            dict(
                sha256=fingerprint,
                checks=checks,
                campaign_sha256=result["actions_sha256"],
                interpreter=interpreter,
                emulator_frames=int(run.meter[0]),
            ),
        )
        assert all(not c["different"] and c["wins"] == c["trials"] for c in checks)
    finally:
        run.close()


if __name__ == "__main__":
    main()
