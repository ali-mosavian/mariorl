"""A regenerated campaign missed 1-4 and left partial game samples in the next fit."""

from __future__ import annotations

import sys
from pathlib import Path

import live_continue
import pytest


@pytest.mark.parametrize("program", ["live_continue", "live_merge"])
@pytest.mark.parametrize("miss", [True, False])
def test_first_life_miss_leaves_no_partial_catalog_and_only_game_losses_trigger_retraining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str, miss: bool
) -> None:
    import live_merge

    def stop(model: Path, out: Path, limit: int) -> list[dict]:
        (out / "1-1.campaign.samples").touch()
        if miss:
            raise live_continue.CampaignMiss("1-4")
        raise OSError("recording failed")

    out = tmp_path / "aligned"
    monkeypatch.setattr(live_continue, "preserve", stop)
    monkeypatch.setattr(sys, "argv", [program, "actor.pt", "base", str(out)])
    with pytest.raises(SystemExit if miss else OSError) as exc:
        (live_continue if program == "live_continue" else live_merge).main()
    if miss:
        assert exc.value.code == 3
    assert not out.exists()
