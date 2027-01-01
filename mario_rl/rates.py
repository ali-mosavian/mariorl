"""Report accepted gameplay and measured emulator work over the same collection interval."""

from __future__ import annotations


def collection_rates(live: int, native: int, seconds: float, *, complete: bool) -> dict:
    wall = max(seconds, 1e-6)
    live_fps = live / wall
    return dict(
        live_frames=live,
        native_frames=native,
        live_fps=live_fps,
        fps=live_fps,  # Existing status clients use this key.
        native_fps=native / wall,
        counters_complete=complete,
    )


def format_rates(status: dict) -> str:
    suffix = "" if status.get("counters_complete", True) else " (partial worker counters)"
    return f"{status['fps']:,.0f} live frames/s   {status['native_fps']:,.0f} emulator frames/s{suffix}"
