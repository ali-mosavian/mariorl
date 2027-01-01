"""Only complete, correctly assigned search traces can spend the shared live budget."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from mario_rl.runtime import Run
from mario_rl.runtime import write_json
from smb3.cluster import Client
from smb3.cluster import Server
from smb3.collect import Start
from smb3.collect import Trial
from smb3.collect import collect
from smb3.coordinator import Round
from smb3.game import Console
from smb3.game import rom_path
from smb3.overworld import boot
from smb3.overworld import enter
from smb3.policy import Network
from smb3.traces import Archive

pytestmark = pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")


@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Start]:
    folder = tmp_path_factory.mktemp("teacher")
    game = Console()
    prefix = boot(game)
    course, path = enter(game)
    level = Start(course, game.save().tobytes())
    (folder / "campaign.bin").write_bytes(prefix + path)
    write_json(folder / "catalog.json", [dict(digest=level.digest, course=asdict(course), offset=len(prefix + path))])
    torch.save(Network().state_dict(), folder / "policy.pt")
    return folder, level


def test_a_partial_upload_or_a_retired_lease_cannot_spend_or_replace_frames(
    tmp_path: Path, source: tuple[Path, Start]
) -> None:
    folder, level = source
    current = Round(tmp_path, folder, folder / "policy.pt", [level], 31, 42, 3, last=True)
    current.join("first", "a", 1)
    job = current.poll("first", [], 0, 0, 0)["jobs"]
    assert current.poll("first", [], 0, 0, 0)["jobs"] == job
    old, (index, trial) = next(iter(job.items()))
    assert index == 0
    row, data = collect(level, Trial(**trial), None)
    current.queue.leases[old].expires = 0
    current.join("second", "b", 1)
    replacement = current.poll("second", [], 0, 0, 0)["jobs"]
    ticket = next(iter(replacement))
    assert replacement[ticket] == (index, trial)
    assert not current.submit("first", old, row, data)
    assert not current.submit("first", ticket, row, data)
    with pytest.raises(ValueError):
        current.submit("second", ticket, dict(row, seed=-1), data)
    with pytest.raises(ValueError):
        current.submit("second", ticket, dict(row, visits=row["visits"] - 1), data)
    assert current.frames == 0
    assert current.submit("second", ticket, row, data)
    assert not current.submit("second", ticket, row, data)
    current.save()
    assert current.status()["frames"] == 31
    assert current.status()["expired"] == 1
    assert (tmp_path / "traces" / "0.z").read_bytes() == data


@pytest.mark.parametrize("error", ["cycle", "missing_leaf", "false_win", "bad_decision", "unbounded_score"])
def test_corrupt_paths_must_be_rejected_before_target_preparation(
    tmp_path: Path, source: tuple[Path, Start], error: str
) -> None:
    folder, level = source
    current = Round(tmp_path, folder, folder / "policy.pt", [level], 31, 42, 3, last=True)
    current.join("worker", "a", 1)
    ticket, (_, trial) = next(iter(current.poll("worker", [], 0, 0, 0)["jobs"].items()))
    row, payload = collect(level, Trial(**trial), None)
    data = Archive.unpack(payload)
    match error:
        case "cycle":
            data.edges["parent"][0] = 0
        case "missing_leaf":
            data.visits["leaf"][0] = -1
        case "false_win":
            row["result"] = "WIN"
        case "bad_decision":
            data.live["frames"][0] -= 1
            data.live["frames"][-1] += 1
        case "unbounded_score":
            data.visits["score"][0] = np.inf
    with pytest.raises(ValueError):
        current.submit("worker", ticket, row, data.pack())
    assert current.frames == 0
    assert current.submit("worker", ticket, row | {"result": "CUTOFF"}, payload)


def test_two_rounds_count_live_and_speculative_frames_separately_and_reload_weights(
    tmp_path: Path, source: tuple[Path, Start], capsys: pytest.CaptureFixture[str]
) -> None:
    folder, level = source
    run = Run(tmp_path, 2, rom_path)
    try:
        with Server(("127.0.0.1", 0), "key").online() as server:
            remote = Client(server.server_address, "key")
            assert json.loads(remote.post("join")) == {"wait": True}
            for i in range(2):
                before = int(run.meter[0])
                weights = tmp_path / f"{i}.pt"
                torch.save(Network().state_dict(), weights)
                current = Round(tmp_path / f"R{i}", folder, weights, [level], 73, 42 + i, 4, last=i == 1)
                server.collect(current, run)
                status = current.status()
                assert status["frames"] == 73
                assert status["hosts"][0]["native"] == int(run.meter[0]) - before > 73
                assert status["native_frames"] == status["hosts"][0]["native"]
                assert status["live_frames"] == status["frames"] == 73
                assert status["fps"] == status["live_fps"] == pytest.approx(73 / status["seconds"])
                assert status["native_fps"] == pytest.approx(status["native_frames"] / status["seconds"])
                assert status["counters_complete"]
                log = capsys.readouterr().out
                assert f"{status['live_fps']:,.0f} live frames/s" in log
                assert f"{status['native_fps']:,.0f} emulator frames/s" in log
                assert status["hosts"][0]["rendered"] == 73
                assert status["branch_frames"] > 73
                assert len(list((tmp_path / "workers").glob("*/policy.pt"))) == i + 1
                assert json.loads(remote.post("join")) == {"wait": not i}
    finally:
        run.close()


def test_last_upload_hid_the_second_hosts_emulator_frames_until_its_final_poll(
    tmp_path: Path, source: tuple[Path, Start]
) -> None:
    folder, level = source
    current = Round(tmp_path, folder, folder / "policy.pt", [level], 31, 42, 3, last=True)
    current.join("first", "a", 1)
    current.join("second", "b", 1)
    assert current.status()["native_frames"] == 0
    ticket, (_, trial) = next(iter(current.poll("first", [], 0, 0, 0)["jobs"].items()))
    row, data = collect(level, Trial(**trial), None)
    assert current.submit("first", ticket, row, data)
    current.poll("first", [], 1.0, 300, 31)
    pending = current.status()
    assert not pending["counters_complete"]
    current.poll("second", [], 0.3, 83, 0)
    current.save()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["counters_complete"]
    assert status["live_frames"] == 31
    assert status["native_frames"] == 383
    assert status["native_fps"] == pytest.approx(383 / pending["seconds"])
    assert status["rendered"] == 31
    assert pending["hosts"][1]["native"] == 0


def test_a_matching_frame_count_cannot_hide_a_different_live_observation(
    tmp_path: Path, source: tuple[Path, Start]
) -> None:
    from smb3.audit import replay

    _, level = source
    row, payload = collect(level, Trial(0, 42, 2, 31, 3), None)
    folder = tmp_path / "traces"
    folder.mkdir()
    path = folder / "0.z"
    path.write_bytes(payload)
    replay(tmp_path, level, row)
    data = Archive.unpack(payload)
    data.live["state"][1, 0] ^= 1
    path.write_bytes(data.pack())
    with pytest.raises(ValueError, match="observation"):
        replay(tmp_path, level, row)
