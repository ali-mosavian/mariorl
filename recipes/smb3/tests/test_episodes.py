"""The first fit must see every interleaved rollout, in the same order as survey training."""

from __future__ import annotations

import time
from pathlib import Path

from distributed import Hub
from recipe_io import read

from smb3.survey import Settings


def test_compacting_by_course_overwrote_the_next_courses_trace(tmp_path: Path) -> None:
    traces = tmp_path / "traces"
    traces.mkdir()
    with Hub(("127.0.0.1", 0), "", {}, [], 0) as hub:
        hub.names = ["first", "second"]
        hub.settings = Settings(17, 16, 0, len(hub.names))
        hub.assigned = {"worker": [(0, 2), (1, 1)]}
        hub.round_id = hub.startup = 0
        hub.folder = tmp_path
        hub.started = time.monotonic()
        hub.frames = 3
        hub.done = {"worker": dict(frames=3, rendered=0)}
        for i, keys in enumerate(((0, 2), (1,))):
            rows = [
                dict(
                    index=k,
                    seed=17 + k,
                    bytes=1,
                    used=1,
                    frames=1,
                    visits=1,
                    delay=0,
                    course=hub.names[i],
                    result="CUTOFF",
                    interrupted=False,
                    counts=dict(values=1, policy=1, explore=1),
                )
                for k in keys
            ]
            hub.store("worker", i, dict(used=len(keys), course=hub.names[i], rows=rows), bytes(keys))
        hub.collected.set()
        hub.complete()
    pairs = [(r["seed"], (traces / f"{r['index']}.z").read_bytes()) for r in read(tmp_path / "episodes.json")]
    assert pairs == [(17, b"\x00"), (18, b"\x01"), (19, b"\x02")]
