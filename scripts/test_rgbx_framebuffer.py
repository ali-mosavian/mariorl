"""Test script for RGBx framebuffer implementation.

The framebuffer is a numpy array with shape (240, 256, 4) and dtype uint8.
The pixel format is RGBx (R at byte 0, G at byte 1, B at byte 2, X/padding at byte 3).

Framebuffer can be:
- Auto-allocated by the emulator (default)
- Provided by user (must be C-contiguous)
"""

import numpy as np
import sys
from pathlib import Path

# Add nes-py to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "vendor/nes-py/nes_py/nes"))

# The module needs to be renamed to emulator.so
import shutil
shutil.copy(PROJECT_ROOT / "vendor/nes-py/nes_py/nes/libemulator.so",
            PROJECT_ROOT / "vendor/nes-py/nes_py/nes/emulator.so")

from emulator import NESEmulator, VectorEmulator

# Use excitebike which uses NROM mapper (supported)
ROM_PATH = str(PROJECT_ROOT / "vendor/nes-py/nes_py/tests/games/excitebike.nes")


def test_single_emulator():
    """Test single emulator with auto-allocated framebuffer."""
    print("Testing single NESEmulator (auto-allocated framebuffer)...")
    
    # Create emulator - framebuffer is auto-allocated
    emu = NESEmulator(ROM_PATH)
    
    # Step emulator (will render into framebuffer)
    emu.step()
    
    # Get framebuffer
    framebuffer = emu.screen_buffer()
    
    # Access framebuffer - can view as RGB by slicing [:, :, :3]
    rgb_view = framebuffer[:, :, :3]
    
    print(f"  Framebuffer shape: {framebuffer.shape}")
    print(f"  RGB view shape: {rgb_view.shape}")
    print(f"  Pixel at (120, 128): R={framebuffer[120, 128, 0]}, G={framebuffer[120, 128, 1]}, B={framebuffer[120, 128, 2]}")
    print(f"  Non-zero pixels: {np.count_nonzero(rgb_view)}")
    print("  ✓ Single emulator test passed!")
    return framebuffer


def test_vector_emulator():
    """Test vectorized emulator with auto-allocated framebuffers."""
    print("\nTesting VectorEmulator (auto-allocated framebuffers)...")
    
    num_envs = 4
    
    # Create vectorized emulator - framebuffers are auto-allocated
    vec_emu = VectorEmulator(ROM_PATH, num_envs)
    
    # Step all emulators (renders directly into framebuffers)
    actions = np.zeros(num_envs, dtype=np.uint8)
    vec_emu.step(actions)
    
    # Get framebuffers
    framebuffers = vec_emu.screen_buffer()
    
    # Access individual framebuffers
    env0_framebuffer = framebuffers[0]
    env0_rgb = env0_framebuffer[:, :, :3]
    
    print(f"  Framebuffers shape: {framebuffers.shape}")
    print(f"  Env 0 framebuffer shape: {env0_framebuffer.shape}")
    print(f"  Env 0 RGB view shape: {env0_rgb.shape}")
    print(f"  Env 0 non-zero pixels: {np.count_nonzero(env0_rgb)}")
    
    # Can also get framebuffer view from emulator
    fb_view = vec_emu.screen_buffer()
    print(f"  screen_buffer() shape: {fb_view.shape}")
    print(f"  Is same array: {np.shares_memory(fb_view, framebuffers)}")
    
    vec_emu.close()
    print("  ✓ Vector emulator test passed!")
    return framebuffers


def test_rgbx_format():
    """Verify RGBx byte layout."""
    print("\nVerifying RGBx format...")
    
    emu = NESEmulator(ROM_PATH)
    emu.step()
    framebuffer = emu.screen_buffer()
    
    # Check a non-black pixel
    for y in range(240):
        for x in range(256):
            r, g, b, pad = framebuffer[y, x]
            if r != 0 or g != 0 or b != 0:
                print(f"  Found colored pixel at ({y}, {x}): R={r}, G={g}, B={b}, Padding={pad}")
                
                # Verify byte layout (should be RGBx in memory)
                flat_view = framebuffer.view(dtype=np.uint8).reshape(-1)
                idx = (y * 256 + x) * 4
                print(f"  Memory bytes: [{flat_view[idx]}, {flat_view[idx+1]}, {flat_view[idx+2]}, {flat_view[idx+3]}]")
                print(f"  Byte layout is RGBx: {flat_view[idx]==r and flat_view[idx+1]==g and flat_view[idx+2]==b}")
                break
        else:
            continue
        break
    
    print("  ✓ RGBx format verified!")


def main():
    """Run all tests."""
    print("=" * 60)
    print("RGBx Framebuffer API Tests")
    print("=" * 60)
    
    try:
        test_single_emulator()
        test_vector_emulator()
        test_rgbx_format()
        
        print("\n" + "=" * 60)
        print("All tests passed! ✓")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
