"""Short runs must report their last frames even if they end between samples."""

import csv
import json
import os
from pathlib import Path

import pytest

from mario_rl.runtime import Run
from smb3.game import Console
from smb3.game import rom_path


@pytest.mark.skipif(not os.environ.get("SMB3_ROM"), reason="SMB3_ROM not set")
def test_live_throughput_includes_the_final_partial_interval_and_counts_rendered_once(tmp_path: Path) -> None:
    run = Run(tmp_path, 1, rom_path, monitor=True)
    try:
        with run.stage("Search"):
            Console().replay(bytes(20))
        with run.stage("Verify"):
            Console(render=True).replay(bytes(5))
    finally:
        run.close()
    with (tmp_path / "throughput.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    timing = json.loads((tmp_path / "timing.json").read_text())
    assert int(samples[0]["frames"]) == 0
    assert int(samples[-1]["frames"]) == timing["frames"] == 25
    assert int(samples[-1]["rendered"]) == timing["rendered"] == 5
    assert float(samples[-1]["elapsed"]) > 0
