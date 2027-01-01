"""Adopt a new policy route only when a fully rendered first-life trial succeeds."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from campaign_data import preserve
from live_continue import preserve as campaign
from live_fit import targets
from margin import deficits
from recipe_io import read

from mario_rl.runtime import write_json
from smb3.atlas import starts
from smb3.policy import Network
from smb3.traces import SAMPLE


@torch.inference_mode()
def deviations(model: Path, folder: Path) -> list[tuple[dict, bool]]:
    rows = read(folder / "catalog.json")
    grouped = [r for k in dict.fromkeys(r["kind"] for r in rows) for r in rows if r["kind"] == k]
    lengths = [(folder / r["file"]).stat().st_size // SAMPLE.itemsize for r in grouped]
    x, y, _ = targets(folder)
    gap = deficits(Network.load(model).to("cuda"), x, y)
    flags = torch.stack([part.max() for part in gap.split(lengths)]).cpu().numpy() >= -0.0003
    return list(zip(grouped, flags, strict=True))


def main() -> None:
    model, base, out = map(Path, sys.argv[1:4])
    out.mkdir()
    new = campaign(model, out, 12000)
    levels = {s.course.name: s for s in starts(render=True)}
    for row, differs in deviations(model, base):
        if row["kind"] == "campaign":
            continue
        if differs:
            attempt = preserve(model, levels[row["course"]], row["delay"], out, 12000)
            print(row["course"], row["delay"], attempt["result"], attempt["frames"])
            if attempt["result"] == "WIN":
                new.append(attempt)
                continue
        (out / row["file"]).hardlink_to(base / row["file"])
        new.append(row)
    write_json(out / "catalog.json", new)


if __name__ == "__main__":
    main()
