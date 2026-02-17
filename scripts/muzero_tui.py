"""Blessed TUI dashboard for MuZero MCTS training.

Renders a 2x2 grid of per-level V(s) error heatmaps plus a stats panel.
Each heatmap cell is a solid block (█) colored by prediction error magnitude:
  Green  = low |V_pred - V_actual|   (accurate prediction)
  Yellow = medium error
  Red    = high error                 (poor prediction)

X-axis: emulator rounds (scrolls right as training progresses)
Y-axis: position bins along the level (bottom = start, top = end)
"""
from __future__ import annotations

import io
import os
import re
import signal
import sys
from dataclasses import dataclass
from dataclasses import field

import numpy as np

try:
    from blessed import Terminal
except ImportError:
    Terminal = None  # type: ignore[assignment, misc]

# ── Constants ──────────────────────────────────────────────────

BLOCK = "█"
MAX_LEVEL_X = 3200
NO_DATA_RGB = (25, 25, 35)
DYNAMICS_RGB = (35, 30, 50)
BORDER_RGB = (70, 70, 90)
TITLE_RGB = (190, 195, 215)
GOOD_RGB = (50, 200, 80)
DIM_RGB = (75, 75, 85)
FLAG_ON_RGB = (80, 255, 80)
FLAG_OFF_RGB = (100, 100, 110)
LABEL_RGB = (100, 105, 130)

# Box drawing (rounded corners like btop)
TL, TR, BL, BR = "╭", "╮", "╰", "╯"
HZ, VT = "─", "│"

# Regex to strip ANSI SGR escape codes for visible-length calculation
_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


# ── Color gradient ─────────────────────────────────────────────

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _build_gradient(
    stops: list[tuple[float, tuple[int, int, int]]],
    n: int = 101,
) -> list[tuple[int, int, int]]:
    """Pre-compute an n-step color gradient from multi-stop definition (btop style)."""
    grad: list[tuple[int, int, int]] = []
    for i in range(n):
        t = i / max(1, n - 1)
        for si in range(len(stops) - 1):
            t0, (r0, g0, b0) = stops[si]
            t1, (r1, g1, b1) = stops[si + 1]
            if t <= t1 or si == len(stops) - 2:
                f = (t - t0) / max(1e-9, t1 - t0)
                f = max(0.0, min(1.0, f))
                grad.append((
                    int(_lerp(r0, r1, f)),
                    int(_lerp(g0, g1, f)),
                    int(_lerp(b0, b1, f)),
                ))
                break
    return grad


# Pre-computed 101-step error gradient (green → yellow → red)
ERROR_GRADIENT = _build_gradient([
    (0.00, (15, 90, 35)),
    (0.15, (40, 190, 60)),
    (0.35, (190, 210, 30)),
    (0.55, (245, 165, 15)),
    (0.80, (255, 70, 15)),
    (1.00, (215, 25, 25)),
])


def error_to_rgb(t: float) -> tuple[int, int, int]:
    """Map normalized error [0,1] to green → yellow → red via pre-computed LUT."""
    idx = int(max(0.0, min(1.0, t)) * 100)
    return ERROR_GRADIENT[idx]


# ── ANSI helpers (raw for speed) ───────────────────────────────

def _mv(row: int, col: int) -> str:
    return f"\033[{row + 1};{col + 1}H"


def _fg(r: int, g: int, b: int) -> str:
    return f"\033[38;2;{r};{g};{b}m"


RST = "\033[0m"
CLR_SCREEN = "\033[2J"
CLR_LINE = "\033[K"


def _vis_len(s: str) -> int:
    """Visible length of a string after stripping ANSI escape codes."""
    return len(_ANSI_RE.sub("", s))


# ── Binning helper ─────────────────────────────────────────────

def bin_vs_errors(
    positions: list[int],
    predictions: list[float],
    actuals: list[float],
    num_bins: int,
    max_x: int = MAX_LEVEL_X,
) -> list[float | None]:
    """Bin V(s) samples by position, return mean |pred - actual| per bin."""
    if not positions:
        return [None] * num_bins
    edges = np.linspace(0, max_x, num_bins + 1)
    pos = np.asarray(positions, dtype=np.float64)
    err = np.abs(np.asarray(predictions) - np.asarray(actuals))
    result: list[float | None] = []
    for i in range(num_bins):
        mask = (pos >= edges[i]) & (pos < edges[i + 1])
        if mask.any():
            result.append(float(err[mask].mean()))
        else:
            result.append(None)
    return result


# ── Per-level panel state ──────────────────────────────────────

@dataclass
class LevelPanel:
    """Accumulates heatmap columns and latest stats for one level."""
    level_name: str
    columns: list[list[float | None]] = field(default_factory=list)
    is_dynamics_col: list[bool] = field(default_factory=list)
    flag: bool = False
    best_x: int = 0
    mae: float = 0.0
    committed: int = 0
    round_idx: int = 0


# ── Dashboard ──────────────────────────────────────────────────

class Dashboard:
    """Blessed TUI for MuZero training — 2x2 level heatmaps + stats bar."""

    def __init__(self, levels: list[tuple[int, int]], total_rounds: int) -> None:
        if Terminal is None:
            raise ImportError("blessed is required for TUI mode: uv add blessed")

        # Try /dev/tty first so we get real terminal dimensions even when
        # stdout is piped.  Fall back to sys.stdout for environments
        # without a controlling terminal (CI, Cursor shell, etc.).
        self._tty: io.TextIOWrapper | None = None
        try:
            tty_fd = os.open("/dev/tty", os.O_RDWR)
            self._tty = io.open(tty_fd, "w", closefd=True)
            self.term = Terminal(stream=self._tty, force_styling=True)
        except OSError:
            self._tty = None
            self.term = Terminal(force_styling=True)
        self.levels = levels
        self.total_rounds = total_rounds

        self.panels: dict[str, LevelPanel] = {}
        for w, s in levels:
            self.panels[f"{w}-{s}"] = LevelPanel(level_name=f"{w}-{s}")

        # Training stats (updated per round)
        self.round_idx = 0
        self.mode = "emulator"
        self.flags = 0
        self.avg_best_x = 0.0
        self.buffer_size = 0
        self.new_samples = 0
        self.env_steps_per_s = 0.0
        self.policy_loss = 0.0
        self.value_loss = 0.0
        self.total_loss = 0.0
        self.val_loss = 0.0
        self.epochs = 0
        self.batches = 0
        self.early_stop = False
        self.fraction_close = 0.0
        self.dynamics_prob = 0.0
        self.status_msg = ""

        # Adaptive error scale
        self._all_errors: list[float] = []
        self._error_scale = 500.0
        self._num_bins = 12
        self._prev_sigwinch: signal.Handlers | None = None

    # ── IO helper ──────────────────────────────────────────────

    def _write(self, data: str) -> None:
        """Write to the real terminal (/dev/tty if available, else stdout)."""
        stream = self._tty if self._tty is not None else sys.stdout
        stream.write(data)
        stream.flush()

    # ── Context manager ────────────────────────────────────────

    def __enter__(self) -> "Dashboard":
        self._write(self.term.enter_fullscreen + self.term.hide_cursor)
        self._prev_sigwinch = signal.getsignal(signal.SIGWINCH)
        signal.signal(signal.SIGWINCH, self._on_resize)
        self._full_redraw()
        return self

    def __exit__(self, *args: object) -> None:
        if self._prev_sigwinch is not None:
            signal.signal(signal.SIGWINCH, self._prev_sigwinch)
        self._write(self.term.exit_fullscreen + self.term.normal_cursor)
        if self._tty is not None:
            self._tty.close()

    def _on_resize(self, signum: int, frame: object) -> None:
        self._full_redraw()

    # ── Layout ─────────────────────────────────────────────────

    def _layout(self) -> dict:
        h = self.term.height
        w = self.term.width
        stats_h = 5
        n_levels = min(4, len(self.panels))
        rows = 2 if n_levels > 2 else 1
        cols = 2 if n_levels > 1 else 1

        grid_h = max(10, h - stats_h)
        # Top row absorbs the remainder so the grid fills exactly
        panel_h_bot = max(8, grid_h // rows)
        panel_h_top = max(8, grid_h - panel_h_bot) if rows > 1 else panel_h_bot
        panel_hs = [panel_h_top, panel_h_bot] if rows > 1 else [panel_h_top]

        # Widths: left panel gets w//cols, right panel gets the rest
        panel_w_left = w // cols
        panel_w_right = w - panel_w_left if cols > 1 else panel_w_left
        panel_ws = [panel_w_left, panel_w_right] if cols > 1 else [panel_w_left]

        # Use the smaller panel height for consistent bin count
        min_ph = min(panel_hs)
        heatmap_h = max(4, min_ph - 3)
        self._num_bins = heatmap_h
        label_w = 6

        stats_y = sum(panel_hs) if rows > 1 else panel_hs[0]
        actual_stats_h = max(stats_h, h - stats_y)

        return {
            "h": h, "w": w, "rows": rows, "cols": cols,
            "panel_hs": panel_hs, "panel_ws": panel_ws,
            "heatmap_h": heatmap_h, "label_w": label_w,
            "stats_y": stats_y, "stats_h": actual_stats_h, "stats_w": w,
        }

    # ── Public API ─────────────────────────────────────────────

    def update_level(
        self,
        round_idx: int,
        level: tuple[int, int],
        flag: bool,
        best_x: int,
        mae: float,
        committed: int,
        positions: list[int],
        predictions: list[float],
        actuals: list[float],
        is_dynamics: bool = False,
    ) -> None:
        name = f"{level[0]}-{level[1]}"
        panel = self.panels.get(name)
        if panel is None:
            return

        panel.flag = flag
        panel.best_x = best_x
        panel.mae = mae
        panel.committed = committed
        panel.round_idx = round_idx

        if positions and predictions and actuals and not is_dynamics:
            errors = bin_vs_errors(
                positions, predictions, actuals, self._num_bins,
            )
            for e in errors:
                if e is not None:
                    self._all_errors.append(e)
            panel.columns.append(errors)
            panel.is_dynamics_col.append(False)
            self._update_error_scale()
        else:
            panel.columns.append([None] * self._num_bins)
            panel.is_dynamics_col.append(True)

        self._full_redraw()

    def update_training(
        self,
        round_idx: int,
        mode: str,
        flags: int,
        avg_best_x: float,
        buffer_size: int,
        new_samples: int,
        env_steps_per_s: float,
        policy_loss: float,
        value_loss: float,
        total_loss: float,
        val_loss: float,
        epochs: int,
        batches: int,
        early_stop: bool,
        fraction_close: float = 0.0,
        dynamics_prob: float = 0.0,
    ) -> None:
        self.round_idx = round_idx
        self.mode = mode
        self.flags = flags
        self.avg_best_x = avg_best_x
        self.buffer_size = buffer_size
        self.new_samples = new_samples
        self.env_steps_per_s = env_steps_per_s
        self.policy_loss = policy_loss
        self.value_loss = value_loss
        self.total_loss = total_loss
        self.val_loss = val_loss
        self.epochs = epochs
        self.batches = batches
        self.early_stop = early_stop
        self.fraction_close = fraction_close
        self.dynamics_prob = dynamics_prob
        self._full_redraw()

    def set_status(self, msg: str) -> None:
        self.status_msg = msg
        self._redraw_status_only()

    # ── Error scale ────────────────────────────────────────────

    def _update_error_scale(self) -> None:
        if len(self._all_errors) < 10:
            return
        sorted_errs = sorted(self._all_errors)
        p90 = sorted_errs[int(len(sorted_errs) * 0.90)]
        self._error_scale = max(100.0, p90)

    # ── Rendering ──────────────────────────────────────────────

    def _full_redraw(self) -> None:
        layout = self._layout()
        buf: list[str] = [CLR_SCREEN]

        names = list(self.panels.keys())
        panel_hs = layout["panel_hs"]
        for idx, name in enumerate(names[:4]):
            r = idx // layout["cols"]
            c = idx % layout["cols"]
            py = sum(panel_hs[:r])
            px = sum(layout["panel_ws"][:c])
            pw = layout["panel_ws"][c % len(layout["panel_ws"])]
            ph = panel_hs[r % len(panel_hs)]
            self._render_level_panel(buf, layout, py, px, pw, ph, self.panels[name])

        self._render_stats_panel(buf, layout)
        self._write("".join(buf))

    def _redraw_status_only(self) -> None:
        layout = self._layout()
        buf: list[str] = []
        self._render_stats_panel(buf, layout)
        self._write("".join(buf))

    # ── Level panel ────────────────────────────────────────────

    def _render_level_panel(
        self,
        buf: list[str],
        layout: dict,
        py: int,
        px: int,
        pw: int,
        ph: int,
        panel: LevelPanel,
    ) -> None:
        hh = layout["heatmap_h"]
        lw = layout["label_w"]
        hw = max(1, pw - lw - 3)  # heatmap width for this panel

        # Build title
        if panel.flag:
            flag_part = _fg(*FLAG_ON_RGB) + "F"
        else:
            flag_part = _fg(*FLAG_OFF_RGB) + "."
        title = (
            f"{_fg(*TITLE_RGB)}{panel.level_name} "
            f"{flag_part} "
            f"{_fg(*TITLE_RGB)}x={panel.best_x} "
            f"mae={panel.mae:.0f}"
            f"{RST}"
        )
        self._render_box(buf, py, px, ph, pw, title)

        # Heatmap rows
        visible_cols = panel.columns[-hw:]
        visible_dyn = panel.is_dynamics_col[-hw:]

        for row_idx in range(hh):
            bin_idx = hh - 1 - row_idx
            sy = py + 1 + row_idx
            if sy >= layout["h"]:
                break

            # Y-axis label
            bin_x = int((bin_idx + 0.5) * MAX_LEVEL_X / self._num_bins)
            if bin_x >= 1000:
                label = f"x{bin_x / 1000:.1f}k"
            else:
                label = f"x{bin_x:4d}"
            label = label.rjust(lw)
            buf.append(_mv(sy, px + 1) + _fg(*LABEL_RGB) + label)

            # Heatmap cells
            hx = px + 1 + lw + 1
            cells: list[str] = []
            pad_count = hw - len(visible_cols)

            if pad_count > 0:
                cells.append(_fg(*NO_DATA_RGB) + BLOCK * pad_count)

            for ci, col_data in enumerate(visible_cols):
                is_dyn = visible_dyn[ci] if ci < len(visible_dyn) else False
                val = col_data[bin_idx] if bin_idx < len(col_data) else None

                if is_dyn:
                    r, g, b = DYNAMICS_RGB
                elif val is None:
                    r, g, b = NO_DATA_RGB
                else:
                    t = val / max(1.0, self._error_scale)
                    r, g, b = error_to_rgb(t)
                cells.append(_fg(r, g, b) + BLOCK)

            buf.append(_mv(sy, hx) + "".join(cells) + RST)

        # Status line at bottom of panel
        status_y = py + ph - 2
        if status_y < layout["h"]:
            committed_str = f"c={panel.committed}" if panel.committed else ""
            round_str = f"R{panel.round_idx}" if panel.round_idx else ""
            status = f"{round_str} {committed_str}"
            buf.append(
                _mv(status_y, px + 2) + _fg(*DIM_RGB) + status[:pw - 4] + RST
            )

    # ── Stats panel ────────────────────────────────────────────

    def _render_stats_panel(self, buf: list[str], layout: dict) -> None:
        sy = layout["stats_y"]
        sw = layout["stats_w"]
        sh = layout["stats_h"]
        max_h = layout["h"]

        if sy >= max_h:
            return

        self._render_box(buf, sy, 0, min(sh, max_h - sy), sw, "Training")

        # Line 1: round + progress bar
        if sy + 1 < max_h:
            progress = self.round_idx / max(1, self.total_rounds)
            bar_w = min(25, max(5, sw - 60))
            filled = int(progress * bar_w)
            bar = (
                _fg(*GOOD_RGB) + BLOCK * filled
                + _fg(*DIM_RGB) + "░" * (bar_w - filled)
                + RST
            )
            line1 = (
                f"{_fg(*TITLE_RGB)}"
                f"R{self.round_idx}/{self.total_rounds} [{self.mode[:3]}] "
                f"flags={self.flags}/{len(self.panels)} "
                f"avg_x={self.avg_best_x:.0f} "
                f"buf={self.buffer_size} "
                f"+{self.new_samples} "
                f"({self.env_steps_per_s:.0f} env/s)"
                f"{RST} {bar} {progress * 100:.0f}%"
            )
            buf.append(_mv(sy + 1, 2) + line1 + CLR_LINE)

        # Line 2: losses + adaptive scheduler
        if sy + 2 < max_h:
            early = " (early)" if self.early_stop else ""
            fc_pct = self.fraction_close * 100
            dp_pct = self.dynamics_prob * 100
            # Color the dyn_prob: green when high, dim when low
            if dp_pct > 50:
                dp_color = _fg(*GOOD_RGB)
            elif dp_pct > 0:
                dp_color = _fg(*TITLE_RGB)
            else:
                dp_color = _fg(*DIM_RGB)
            line2 = (
                f"{_fg(*TITLE_RGB)}"
                f"pol={self.policy_loss:.3f} val={self.value_loss:.3f} "
                f"tot={self.total_loss:.3f} v_l={self.val_loss:.3f} "
                f"ep={self.epochs} bat={self.batches}{early}"
                f"  {dp_color}fc={fc_pct:.0f}% dyn={dp_pct:.0f}%"
                f"{RST}"
            )
            buf.append(_mv(sy + 2, 2) + line2 + CLR_LINE)

        # Line 3: error scale legend + status message
        if sy + 3 < max_h:
            legend_w = 20
            legend_cells: list[str] = []
            for li in range(legend_w):
                t = li / max(1, legend_w - 1)
                r, g, b = error_to_rgb(t)
                legend_cells.append(_fg(r, g, b) + BLOCK)
            legend_str = "".join(legend_cells)
            scale_str = (
                f"{_fg(*DIM_RGB)}err: {RST}"
                f"{legend_str}"
                f"{_fg(*DIM_RGB)} 0{HZ}{HZ}{int(self._error_scale)}{RST}"
            )
            status_part = ""
            if self.status_msg:
                status_part = f"  {_fg(*DIM_RGB)}{self.status_msg}{RST}"
            buf.append(_mv(sy + 3, 2) + scale_str + status_part + CLR_LINE)

    # ── Box drawing ────────────────────────────────────────────

    def _render_box(
        self,
        buf: list[str],
        y: int,
        x: int,
        h: int,
        w: int,
        title: str = "",
        max_h: int = 0,
    ) -> None:
        if max_h <= 0:
            max_h = self.term.height
        fg_b = _fg(*BORDER_RGB)

        # Top border with title
        if y < max_h:
            if title:
                raw_title = f" {title} "
                vlen = _vis_len(raw_title)
                fill = max(0, w - 3 - vlen)
                top = f"{fg_b}{TL}{HZ}{RST}{raw_title}{fg_b}{HZ * fill}{TR}{RST}"
            else:
                top = f"{fg_b}{TL}{HZ * (w - 2)}{TR}{RST}"
            buf.append(_mv(y, x) + top)

        # Side borders
        for row in range(1, h - 1):
            if y + row >= max_h:
                break
            buf.append(_mv(y + row, x) + fg_b + VT + RST)
            buf.append(_mv(y + row, x + w - 1) + fg_b + VT + RST)

        # Bottom border
        if y + h - 1 < max_h:
            buf.append(
                _mv(y + h - 1, x) + fg_b + BL + HZ * (w - 2) + BR + RST
            )
