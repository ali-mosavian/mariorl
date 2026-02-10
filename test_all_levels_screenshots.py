#!/usr/bin/env python3
"""Test script to load all 32 Mario levels and save screenshots."""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vendor/fceumm-env"))

import numpy as np
import mario_fceumm_env
from PIL import Image

# All 32 levels in Super Mario Bros (world, stage, area)
SMB_LEVELS = [
    # World 1
    (1, 1, 1), (1, 2, 3), (1, 3, 4), (1, 4, 5),
    # World 2
    (2, 1, 1), (2, 2, 3), (2, 3, 4), (2, 4, 5),
    # World 3
    (3, 1, 1), (3, 2, 2), (3, 3, 3), (3, 4, 4),
    # World 4
    (4, 1, 1), (4, 2, 3), (4, 3, 4), (4, 4, 5),
    # World 5
    (5, 1, 1), (5, 2, 2), (5, 3, 3), (5, 4, 4),
    # World 6
    (6, 1, 1), (6, 2, 2), (6, 3, 3), (6, 4, 4),
    # World 7
    (7, 1, 1), (7, 2, 3), (7, 3, 4), (7, 4, 5),
    # World 8
    (8, 1, 1), (8, 2, 2), (8, 3, 3), (8, 4, 4),
]


def save_screenshot(screen_buffer, filename):
    """Save a screen buffer as PNG (RGBX -> RGB)."""
    # screen_buffer is (240, 256, 4) - RGBX
    # Convert to RGB by dropping the last channel
    rgb = screen_buffer[:, :, :3]
    img = Image.fromarray(rgb, mode="RGB")
    img.save(filename)


def test_all_levels():
    """Load all 32 levels and save screenshots."""
    print("=" * 70)
    print("Testing All 32 Super Mario Bros Levels")
    print("=" * 70)
    
    rom_path = ".venv/lib/python3.12/site-packages/gym_super_mario_bros/roms/super-mario-bros.nes"
    output_dir = "level_screenshots"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nScreenshots will be saved to: {output_dir}/")
    
    print("\n" + "=" * 70)
    print("Loading and capturing all 32 levels...")
    print("=" * 70)
    print("(Note: Each level will create a new environment to test full initialization)")
    
    successful = 0
    failed = []
    
    for idx, (world, stage, area) in enumerate(SMB_LEVELS, 1):
        level_name = f"{world}-{stage}"
        print(f"\n[{idx:2d}/32] Level {level_name} (area {area})...")
        
        try:
            # Create environment for this specific level
            print(f"  → Creating environment for level {world}-{stage}-{area}...")
            env = mario_fceumm_env.VectorMarioFCEUMMEnv(
                rom_path=rom_path,
                num_envs=1,
                level_mode=mario_fceumm_env.LevelMode.SINGLE,
                default_level=[world, stage, area],
                auto_reset=False
            )
            
            # Reset to load the level
            print(f"  → Resetting to load snapshot...")
            (info,) = env.reset()
            game_info = info[0]
            
            # Verify we're in the right level
            if game_info["world"] != world or game_info["stage"] != stage:
                print(f"  ✗ WARNING: Expected {world}-{stage}, "
                      f"got {game_info['world']}-{game_info['stage']}")
            
            # Get the screen buffer
            screens = env.screen_buffer()
            screen = screens[0]  # (240, 256, 4)
            
            # Save screenshot
            filename = f"{output_dir}/level_{world}-{stage}-{area}.png"
            save_screenshot(screen, filename)
            
            print(f"  ✓ Screenshot saved: {filename}")
            print(f"  ✓ Info: world={game_info['world']}, stage={game_info['stage']}, "
                  f"area={game_info['area']}, x_pos={game_info['x_pos']}, time={game_info['time']}")
            
            # Clean up this environment
            env.close()
            
            successful += 1
            
        except Exception as e:
            print(f"  ✗ FAILED: {e}")
            failed.append((world, stage, area, str(e)))
            # Try to clean up if env was created
            try:
                env.close()
            except:
                pass
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Successful: {successful}/32")
    print(f"Failed: {len(failed)}/32")
    
    if failed:
        print("\nFailed levels:")
        for world, stage, area, error in failed:
            print(f"  - Level {world}-{stage}-{area}: {error}")
    else:
        print("\n🎉 All 32 levels loaded successfully!")
    
    print(f"\nScreenshots saved to: {output_dir}/")
    print("You can view them with: ls -lh level_screenshots/")
    
    return successful == 32


def create_level_grid():
    """Create a grid image showing all 32 levels."""
    print("\n" + "=" * 70)
    print("Creating level grid image...")
    print("=" * 70)
    
    output_dir = "level_screenshots"
    
    # Check if screenshots exist
    if not os.path.exists(output_dir):
        print("✗ Screenshots directory not found. Run test first.")
        return
    
    # Load all screenshots
    images = []
    for world, stage, area in SMB_LEVELS:
        filename = f"{output_dir}/level_{world}-{stage}-{area}.png"
        if os.path.exists(filename):
            img = Image.open(filename)
            images.append(img)
        else:
            print(f"✗ Missing: {filename}")
            return
    
    if len(images) != 32:
        print(f"✗ Expected 32 images, found {len(images)}")
        return
    
    # Create 8x4 grid (8 worlds, 4 stages per world)
    img_width, img_height = images[0].size
    grid_width = img_width * 4  # 4 stages per row
    grid_height = img_height * 8  # 8 worlds
    
    grid = Image.new("RGB", (grid_width, grid_height))
    
    for idx, img in enumerate(images):
        row = idx // 4  # World (0-7)
        col = idx % 4   # Stage (0-3)
        x = col * img_width
        y = row * img_height
        grid.paste(img, (x, y))
    
    grid_filename = f"{output_dir}/all_levels_grid.png"
    grid.save(grid_filename)
    print(f"✓ Grid saved: {grid_filename}")
    print(f"  Grid size: {grid_width}x{grid_height}")


if __name__ == "__main__":
    success = test_all_levels()
    
    if success:
        create_level_grid()
        print("\n✅ All tests passed! All 32 levels are working.")
    else:
        print("\n❌ Some levels failed. Check the output above.")
        sys.exit(1)
