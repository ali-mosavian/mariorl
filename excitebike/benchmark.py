"""Time fresh local self-play from collector launch through shutdown, then audit every race."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mario_rl.runtime import write_json

from .audit import audit
from .collect import arguments


def trace_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for race in json.loads((folder / "races.json").read_bytes()):
        for part in ("demos", "branches"):
            digest.update((folder / part / race["file"]).read_bytes())
    return digest.hexdigest()


def measure(out: Path, actor: Path, frames: int, workers: int, seed: int) -> dict:
    # The collector resumes individual episodes. A benchmark must never credit work from a previous run.
    out.mkdir(parents=True, exist_ok=False)
    folder = out / "round-01"
    command = [
        sys.executable,
        "-m",
        "excitebike.collect",
        "--actor",
        str(actor),
        "--out",
        str(folder),
        "--frames",
        str(frames),
        "--workers",
        str(workers),
        "--seed",
        str(seed),
    ]
    env = dict(os.environ, MKL_CBWR="COMPATIBLE")
    start = time.perf_counter()
    subprocess.run(command, env=env, check=True)
    elapsed = time.perf_counter() - start
    counts = audit(folder)
    (stage,) = json.loads((folder / "timing.json").read_bytes())["stages"]
    if counts["frames"] != frames or counts != json.loads((folder / "collected.json").read_bytes()):
        raise RuntimeError("Race audit disagrees with collection")
    if not stage["frames"] > stage["rendered"] >= frames:
        raise RuntimeError("Missing emulator or rendered replay frames")
    result = dict(
        workers=workers,
        live_frames=frames,
        seconds=elapsed,
        live_fps=frames / elapsed,
        collection_seconds=stage["wall_seconds"],
        native_frames=stage["frames"],
        rendered_frames=stage["rendered"],
        simulations=counts["rollouts"],
        trace_sha256=trace_digest(folder),
    )
    write_json(out / "throughput.json", result)
    return result


def main() -> None:
    args = arguments(__doc__)
    result = measure(args.out, args.actor, args.frames, args.workers, args.seed)
    print(
        f"{args.frames:,} live frames in {result['seconds']:.2f}s including startup, {result['live_fps']:,.2f} live fps"
    )
    from .charts import selfplay

    selfplay(args.out)


if __name__ == "__main__":
    main()
