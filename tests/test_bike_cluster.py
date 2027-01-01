"""Distributed collection must preserve the serial stream order, frame count and every branch."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from excitebike import cluster
from excitebike.audit import audit
from excitebike.cluster import Client
from excitebike.cluster import Server
from excitebike.collect import STREAMS
from excitebike.collect import quotas
from excitebike.collect import race_args
from excitebike.coordinator import PARTS
from excitebike.coordinator import Round
from excitebike.game import LIMIT
from excitebike.game import rom_path
from excitebike.leases import LEASE_SECONDS
from excitebike.leases import Queue
from mario_rl.runtime import Run


@pytest.mark.parametrize(("budget", "rehearse"), [(11, False), (10_000_013, False), (3_456_789, True)])
def test_out_of_order_hosts_match_serial_streams_down_to_the_last_partial_race(budget: int, rehearse: bool) -> None:
    seed = 10001
    rng = random.Random(135)
    queue = Queue(budget, seed, rehearse)
    expected = {}
    for stream, left in enumerate(quotas(budget)):
        index = stream
        while left:
            key, mode, track, delay, episode_seed, _, standard = race_args(seed, index, left, rehearse)
            length = rng.randrange(1, (6 if standard and track == 1 else 2) * LIMIT + 1)
            used = min(left, length)
            expected[index] = (key, mode, track, delay, episode_seed, used, standard)
            left -= used
            index += STREAMS
    pending = {"a": {}, "b": {}}
    seen = set()
    while len(seen) < len(expected):
        for who, slots in (("a", 32), ("b", 16)):
            tasks = pending[who]
            tasks.update(queue.pull(who, slots, list(tasks), 0))
            assert len(tasks) <= slots
        if not seen and budget > 1_000_000:
            assert sum(map(len, pending.values())) == 48
        tasks = rng.choice([x for x in pending.values() if x])
        ticket = rng.choice(list(tasks))
        key, mode, track, delay, episode_seed, cap, standard = tasks.pop(ticket)
        assert key not in seen
        used = expected[key][5]
        assert used <= cap
        assert (key, mode, track, delay, episode_seed, used, standard) == expected[key]
        queue.complete(ticket, used)
        seen.add(key)
    assert not queue.leases and not any(queue.free) and not any(queue.active)


def test_lost_reply_and_long_race_heartbeat_never_duplicate_an_assignment() -> None:
    queue = Queue(1, 10001)
    jobs = queue.pull("a", 1, [], 0)
    assert queue.pull("a", 1, [], 1) == jobs
    assert not queue.pull("a", 1, list(jobs), LEASE_SECONDS - 1)
    assert not queue.pull("b", 1, [], LEASE_SECONDS + 1)
    replacement = queue.pull("b", 1, [], LEASE_SECONDS * 2)
    assert list(replacement.values()) == list(jobs.values())
    assert replacement.keys().isdisjoint(jobs)
    assert queue.expired == 1
    queue.complete(next(iter(replacement)), 1)
    assert not queue.pull("a", 1, [], LEASE_SECONDS * 3)


@pytest.mark.skipif(
    not os.getenv("EXCITEBIKE_ROUND") or not os.getenv("EXCITEBIKE_ACTOR"), reason="requires recorded self-play"
)
def test_expired_repeated_or_truncated_uploads_cannot_add_frames_or_replace_a_race(tmp_path: Path) -> None:
    folder = Path(os.environ["EXCITEBIKE_ROUND"])
    rows = json.loads((folder / "episodes/000000.json").read_text())
    parts = [folder / part / row["file"] for row in rows for part in PARTS]
    payload = b"".join(path.read_bytes() for path in parts)
    sizes = [path.stat().st_size for path in parts]
    run = Round(Path(os.environ["EXCITEBIKE_ACTOR"]), tmp_path, 10_000_000, 10001)
    run.join("a", "first", 1)
    old = next(iter(run.poll("a", [], 0, 0, 0)["jobs"]))
    run.queue.leases[old].expires = 0
    run.join("b", "second", 1)
    new = next(iter(run.poll("b", [], 0, 0, 0)["jobs"]))
    assert not run.submit("a", old, rows, sizes, payload)
    assert not run.submit("a", new, rows, sizes, payload)
    with pytest.raises(ValueError, match="Truncated"):
        run.submit("b", new, rows, sizes, payload[:-1])
    with pytest.raises(ValueError, match="assignment"):
        run.submit("b", new, [dict(rows[0], file="../bad.npz"), *rows[1:]], sizes, payload)
    assert run.frames == 0
    assert run.submit("b", new, rows, sizes, payload)
    assert not run.submit("b", new, rows, sizes, payload)
    assert run.frames == sum(r["frames"] for r in rows)
    for path in parts:
        assert (tmp_path / path.relative_to(folder)).read_bytes() == path.read_bytes()
    run.poll("b", [], 15.0, 100000, 1800)
    with Server(("127.0.0.1", 0), "key").online() as server:
        server.run = run
        status = json.loads(Client(server.server_address, "key").post("status"))
    assert status["live_frames"] == run.frames
    assert status["native_frames"] == 100000
    assert status["fps"] == pytest.approx(run.frames / status["wall_seconds"])
    assert status["live_fps"] == status["fps"]
    assert status["native_fps"] == pytest.approx(100000 / status["wall_seconds"])
    assert status["rollouts"] == sum(row["rollouts"] for row in rows)
    assert sum(w["fps"] for w in status["hosts"]) == pytest.approx(status["fps"])


def test_idle_listener_rejects_bad_keys_and_waits_for_the_first_round() -> None:
    with Server(("127.0.0.1", 0), "key").online() as server:
        with pytest.raises(RuntimeError, match="403"):
            Client(server.server_address, "wrong").post("join")
        assert json.loads(Client(server.server_address, "key").post("join")) == {"wait": True}


def test_mac_can_read_status_without_torch_or_the_linux_emulator(tmp_path: Path) -> None:
    key = tmp_path / "cluster.key"
    key.write_text("a" * 64)
    with Server(("127.0.0.1", 0), "Bearer " + key.read_text()).online() as server:
        host, port = server.server_address
        cmd = [sys.executable, "-S", "-m", "excitebike.remote", host, "--port", str(port), "--key-file", str(key)]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5)
        assert result.stdout.strip() == "Waiting for self-play"


def test_fast_remote_finish_must_not_make_local_worker_block_the_next_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_wait(seconds: float) -> None:
        pytest.fail("The learner is waiting for itself to publish the next round")

    with Server(("127.0.0.1", 0), "key").online() as server:
        server.run = SimpleNamespace(finished=1.0, last=False)
        monkeypatch.setattr(cluster, "time", SimpleNamespace(sleep=no_wait))
        local = SimpleNamespace(out=tmp_path, workers=1)
        client = Client(server.server_address, "key")
        client.work(local, tmp_path)


@pytest.mark.skipif(
    not os.getenv("EXCITEBIKE_ACTOR") or not os.getenv("EXCITEBIKE_ROUND") or not os.getenv("EXCITEBIKE_ROM"),
    reason="requires the ROM and two policy/value checkpoints",
)
def test_connected_pool_reloads_each_round_and_counts_only_that_round(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = Run(tmp_path, 2, rom_path)
    try:
        native = 0
        with Server(("127.0.0.1", 0), "key").online() as server:
            client = Client(server.server_address, "key")
            for index, key in enumerate(("EXCITEBIKE_ACTOR", "EXCITEBIKE_ROUND")):
                current = Round(
                    Path(os.environ[key]), tmp_path / str(index), 67, 10001 + index, bool(index), last=bool(index)
                )
                server.collect(current, run)
                summary = json.loads((current.folder / "distributed.json").read_text())
                before = run.cpu.value
                verified = audit(current.folder, run=run)
                assert run.cpu.value > before
                assert summary["live_frames"] == verified["frames"] == 67
                assert verified == audit(current.folder)
                assert summary["native_frames"] == int(run.meter[0]) - native > 67
                native = int(run.meter[0])
                assert json.loads(client.post("join")) == {"wait": not index}
                assert summary["hosts"][0]["stopped"]
                assert summary["counters_complete"]
                log = capsys.readouterr().out
                assert "local emulator frames" in log
                assert f"{summary['live_fps']:,.0f} live frames/s" in log
                assert f"{summary['native_fps']:,.0f} emulator frames/s" in log
    finally:
        run.close()
