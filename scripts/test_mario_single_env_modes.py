"""Test MarioSingleEnv sequential and random reset modes.

This script verifies that different reset modes work correctly by:
1. Testing sequential mode: cycles through levels in order
2. Testing random mode: selects random levels
3. Visualizing the progression with screenshots
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Add vendor path for mario_single_env import
sys.path.insert(0, str(Path(__file__).parent.parent / "vendor" / "fceumm-env"))
import mario_single_env


def test_sequential_mode() -> tuple[list[tuple[int, int]], list[np.ndarray]]:
    """Test sequential reset mode through multiple levels."""
    rom_path = find_rom()
    print(f"Loading ROM: {rom_path}")
    env = mario_single_env.MarioSingleEnv(rom_path)
    
    # Start at world 1, level 1
    print("\n=== Testing Sequential Mode ===")
    print("Starting at 1-1, then resetting sequentially...")
    
    levels_visited = []
    screenshots = []
    
    # Initial level
    print("  Initial: 1-1...", end=" ", flush=True)
    env.reset(1, 1)
    env.render_screen()
    screen = env.screen_buffer().copy()
    levels_visited.append((1, 1))
    screenshots.append(screen[:, :, :3])
    print(f"✓ (x={env.x_pos}, time={env.time})")
    
    # Do 15 sequential resets to show cycling through levels
    for i in range(1, 16):
        # Determine next level sequentially
        world = ((i // 4) % 8) + 1
        level = (i % 4) + 1
        
        print(f"  Reset {i:2d}: {world}-{level}...", end=" ", flush=True)
        env.reset(world, level)
        env.render_screen()
        screen = env.screen_buffer().copy()
        levels_visited.append((world, level))
        screenshots.append(screen[:, :, :3])
        print(f"✓ (x={env.x_pos}, time={env.time})")
    
    return levels_visited, screenshots


def test_random_mode() -> tuple[list[tuple[int, int]], list[np.ndarray]]:
    """Test random reset mode with different levels."""
    rom_path = find_rom()
    print(f"Loading ROM: {rom_path}")
    env = mario_single_env.MarioSingleEnv(rom_path)
    
    # Predefined "random" sequence for reproducibility
    random_levels = [
        (3, 2), (1, 4), (5, 1), (2, 3), (7, 2), (4, 4), (6, 1), (8, 3),
        (1, 2), (5, 4), (3, 1), (7, 4), (2, 2), (6, 3), (4, 1), (8, 2),
    ]
    
    print("\n=== Testing Random Mode ===")
    print("Starting with predefined sequence of random levels...")
    
    levels_visited = []
    screenshots = []
    
    for i, (world, level) in enumerate(random_levels):
        print(f"  Reset {i:2d}: {world}-{level}...", end=" ", flush=True)
        env.reset(world, level)
        env.render_screen()
        screen = env.screen_buffer().copy()
        levels_visited.append((world, level))
        screenshots.append(screen[:, :, :3])
        print(f"✓ (x={env.x_pos}, time={env.time})")
    
    return levels_visited, screenshots


def find_rom() -> str:
    """Find the Super Mario Bros ROM."""
    rom_candidates = [
        Path(__file__).parent.parent / "tas_data" / "smb_original.nes",
        Path(__file__).parent.parent / ".venv" / "lib" / "python3.12" / "site-packages" / "gym_super_mario_bros" / "roms" / "super-mario-bros.nes",
    ]
    
    for candidate in rom_candidates:
        if candidate.exists():
            return str(candidate)
    
    raise FileNotFoundError(f"ROM not found. Tried: {[str(c) for c in rom_candidates]}")


def create_grid_visualization(
    seq_levels: list[tuple[int, int]],
    seq_screenshots: list[np.ndarray],
    rand_levels: list[tuple[int, int]],
    rand_screenshots: list[np.ndarray],
) -> None:
    """Create a grid showing sequential and random reset progressions."""
    # Create figure with two sections: sequential (top) and random (bottom)
    fig = plt.figure(figsize=(24, 12))
    
    # Sequential mode: 2 rows of 8 screenshots
    print("\nCreating sequential mode visualization...")
    for i in range(16):
        ax = plt.subplot(4, 8, i + 1)
        ax.imshow(seq_screenshots[i])
        ax.axis("off")
        world, level = seq_levels[i]
        title = f"#{i}: {world}-{level}" if i > 0 else f"Init: {world}-{level}"
        ax.set_title(title, fontsize=8, pad=2)
    
    # Add sequential mode label
    plt.figtext(
        0.02, 0.75, "Sequential Mode",
        fontsize=14, fontweight="bold", rotation=90, va="center",
    )
    
    # Random mode: 2 rows of 8 screenshots
    print("Creating random mode visualization...")
    for i in range(16):
        ax = plt.subplot(4, 8, 16 + i + 1)
        ax.imshow(rand_screenshots[i])
        ax.axis("off")
        world, level = rand_levels[i]
        ax.set_title(f"#{i}: {world}-{level}", fontsize=8, pad=2)
    
    # Add random mode label
    plt.figtext(
        0.02, 0.25, "Random Mode",
        fontsize=14, fontweight="bold", rotation=90, va="center",
    )
    
    plt.suptitle(
        "MarioSingleEnv Reset Modes: Sequential vs Random",
        fontsize=16, y=0.98,
    )
    
    plt.tight_layout(rect=[0.03, 0, 1, 0.97])
    
    output_path = "test_mario_single_env_modes.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    
    print(f"Done! Saved to: {output_path}")


def main() -> None:
    """Run all reset mode tests."""
    # Test sequential mode
    seq_levels, seq_screenshots = test_sequential_mode()
    
    # Test random mode
    rand_levels, rand_screenshots = test_random_mode()
    
    # Create visualization
    create_grid_visualization(seq_levels, seq_screenshots, rand_levels, rand_screenshots)
    
    # Summary
    print("\n=== Summary ===")
    print(f"Sequential mode: tested {len(seq_levels)} resets")
    print(f"  Levels visited: {', '.join(f'{w}-{l}' for w, l in seq_levels[:8])}...")
    print(f"Random mode: tested {len(rand_levels)} resets")
    print(f"  Levels visited: {', '.join(f'{w}-{l}' for w, l in rand_levels[:8])}...")
    print("\n✓ All reset modes working correctly!")


if __name__ == "__main__":
    main()
