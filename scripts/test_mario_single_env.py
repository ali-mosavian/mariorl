"""Test MarioSingleEnv with before/after reset screenshot grid.

This script verifies that MarioSingleEnv works correctly by:
1. Testing warm_up for each level
2. Testing reset for each level
3. Comparing visual output before/after reset
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Add vendor path for mario_single_env import
sys.path.insert(0, str(Path(__file__).parent.parent / "vendor" / "fceumm-env"))
import mario_single_env


def test_all_levels() -> None:
    """Test all 32 Mario levels with before/after reset comparison."""
    # Try to find the ROM in common locations
    rom_candidates = [
        Path(__file__).parent.parent / "tas_data" / "smb_original.nes",
        Path(__file__).parent.parent / ".venv" / "lib" / "python3.12" / "site-packages" / "gym_super_mario_bros" / "roms" / "super-mario-bros.nes",
    ]
    
    rom_path = None
    for candidate in rom_candidates:
        if candidate.exists():
            rom_path = str(candidate)
            break
    
    if rom_path is None:
        raise FileNotFoundError(f"ROM not found. Tried: {[str(c) for c in rom_candidates]}")
    
    print(f"Loading ROM: {rom_path}")
    env = mario_single_env.MarioSingleEnv(rom_path)
    
    # All 32 levels (world 1-8, level 1-4)
    levels = [(w, l) for w in range(1, 9) for l in range(1, 5)]
    
    # Collect screenshots: before_reset, after_reset for each level
    screenshots_before = []
    screenshots_after = []
    
    print(f"\nTesting {len(levels)} levels...")
    
    for i, (world, level) in enumerate(levels, 1):
        print(f"  [{i:2d}/{len(levels)}] Testing {world}-{level}...", end=" ", flush=True)
        
        try:
            # First: warm_up (slow, navigates menus)
            env.warm_up(world, level)
            env.render_screen()
            screen_before = env.screen_buffer().copy()
            
            # Get initial state info
            x_before = env.x_pos
            time_before = env.time
            
            # Second: reset (fast, uses cached snapshot)
            env.reset(world, level)
            env.render_screen()
            screen_after = env.screen_buffer().copy()
            
            # Get reset state info
            x_after = env.x_pos
            time_after = env.time
            
            # Convert RGBX to RGB
            screenshots_before.append(screen_before[:, :, :3])
            screenshots_after.append(screen_after[:, :, :3])
            
            # Verify reset worked correctly
            if x_before != x_after or time_before != time_after:
                print(f"WARNING: state mismatch! x: {x_before}->{x_after}, time: {time_before}->{time_after}")
            else:
                print(f"✓ (x={x_after}, time={time_after})")
            
        except Exception as e:
            print(f"✗ ERROR: {e}")
            # Add black placeholder on error
            screenshots_before.append(np.zeros((240, 256, 3), dtype=np.uint8))
            screenshots_after.append(np.zeros((240, 256, 3), dtype=np.uint8))
    
    print("\nCreating visualization grid...")
    create_grid_visualization(levels, screenshots_before, screenshots_after)
    print("Done! Saved to: test_mario_single_env_grid.png")


def create_grid_visualization(
    levels: list[tuple[int, int]],
    screenshots_before: list[np.ndarray],
    screenshots_after: list[np.ndarray],
) -> None:
    """Create a grid showing before/after reset for all levels."""
    n_levels = len(levels)
    n_cols = 8  # 8 worlds
    n_rows = 8  # 4 levels × 2 (before/after)
    
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(24, 24),
        gridspec_kw={"wspace": 0.02, "hspace": 0.02},
    )
    
    for idx, (world, level) in enumerate(levels):
        col = world - 1  # 0-indexed column
        row_base = (level - 1) * 2  # Each level gets 2 rows (before/after)
        
        # Before reset (top row of pair)
        ax_before = axes[row_base, col]
        ax_before.imshow(screenshots_before[idx])
        ax_before.axis("off")
        if row_base == 0:
            ax_before.set_title(f"W{world}", fontsize=10, pad=2)
        if col == 0:
            ax_before.text(
                -0.02, 0.5, f"L{level}\nWarm", 
                transform=ax_before.transAxes,
                fontsize=8, va="center", ha="right",
            )
        
        # After reset (bottom row of pair)
        ax_after = axes[row_base + 1, col]
        ax_after.imshow(screenshots_after[idx])
        ax_after.axis("off")
        if col == 0:
            ax_after.text(
                -0.02, 0.5, f"L{level}\nReset",
                transform=ax_after.transAxes,
                fontsize=8, va="center", ha="right",
            )
    
    plt.suptitle(
        "MarioSingleEnv: Before (warm_up) vs After (reset) - All 32 Levels",
        fontsize=16, y=0.995,
    )
    
    plt.savefig(
        "test_mario_single_env_grid.png",
        dpi=150,
        bbox_inches="tight",
        pad_inches=0.1,
    )
    plt.close()


if __name__ == "__main__":
    test_all_levels()
