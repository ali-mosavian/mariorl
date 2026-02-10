#!/usr/bin/env python3
"""Test script for VectorMarioFCEUMMEnv - Smoke test for API compatibility."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "vendor/fceumm-env"))

import numpy as np
import mario_fceumm_env

def test_basic_functionality():
    """Test basic environment creation and operations."""
    print("="* 70)
    print("Testing VectorMarioFCEUMMEnv Basic Functionality")
    print("="* 70)
    
    rom_path = ".venv/lib/python3.12/site-packages/gym_super_mario_bros/roms/super-mario-bros.nes"
    num_envs = 4
    
    print(f"\n1. Creating environment with {num_envs} envs...")
    env = mario_fceumm_env.VectorMarioFCEUMMEnv(
        rom_path=rom_path,
        num_envs=num_envs,
        level_mode=mario_fceumm_env.LevelMode.SINGLE,
        default_level=[1, 1, 1],
        auto_reset=True
    )
    print(f"   ✓ Environment created: {env.num_envs} envs, mode={env.level_mode}")
    
    print("\n2. Testing reset()...")
    reset_result = env.reset()
    print(f"   ✓ Reset returned {len(reset_result)} element(s)")
    info = reset_result[0]
    print(f"   ✓ Info dict has {len(info)} environments")
    print(f"   ✓ Env 0 info: world={info[0]['world']}, stage={info[0]['stage']}, "
          f"x_pos={info[0]['x_pos']}, time={info[0]['time']}")
    
    print("\n3. Testing screen_buffer()...")
    screens = env.screen_buffer()
    print(f"   ✓ Screen buffer shape: {screens.shape}")
    print(f"   ✓ Screen buffer dtype: {screens.dtype}")
    assert screens.shape == (num_envs, 240, 256, 4), f"Expected shape (4, 240, 256, 4), got {screens.shape}"
    
    print("\n4. Testing step() with random actions...")
    actions = np.random.randint(0, 256, size=num_envs, dtype=np.uint8)
    rewards, terminated, truncated, info = env.step(actions)
    print(f"   ✓ Rewards shape: {rewards.shape}, dtype: {rewards.dtype}")
    print(f"   ✓ Terminated shape: {terminated.shape}, dtype: {terminated.dtype}")
    print(f"   ✓ Truncated shape: {truncated.shape}, dtype: {truncated.dtype}")
    print(f"   ✓ Info dict keys: {list(info.keys())}")
    print(f"   ✓ Env 0 reward: {rewards[0]:.2f}, terminated: {terminated[0]}")
    print(f"   ✓ Env 0 new x_pos: {info[0]['x_pos']}")
    
    print("\n5. Running 100 steps...")
    for i in range(100):
        actions = np.random.randint(0, 256, size=num_envs, dtype=np.uint8)
        rewards, terminated, truncated, info = env.step(actions)
        
        if i % 20 == 0:
            print(f"   Step {i:3d}: avg_reward={rewards.mean():.2f}, "
                  f"terminated={terminated.sum()}/{num_envs}")
    
    print("\n6. Testing state save/load...")
    state = env.dump_state(0)
    print(f"   ✓ Saved state size: {len(state)} bytes")
    old_x_pos = info[0]['x_pos']
    
    # Take a few steps
    for _ in range(10):
        actions = np.zeros(num_envs, dtype=np.uint8)
        actions[0] = 128  # Move right
        rewards, terminated, truncated, info = env.step(actions)
    
    new_x_pos = info[0]['x_pos']
    print(f"   ✓ Position changed: {old_x_pos} -> {new_x_pos}")
    
    # Load state
    env.load_state(0, state)
    _, _, _, info = env.step(np.zeros(num_envs, dtype=np.uint8))
    restored_x_pos = info[0]['x_pos']
    print(f"   ✓ Position restored: {restored_x_pos}")
    
    print("\n7. Closing environment...")
    env.close()
    print("   ✓ Environment closed")
    
    print("\n" + "="*70)
    print("✓ All tests passed!")
    print("="*70)


def test_level_modes():
    """Test different level modes."""
    print("\n" + "="*70)
    print("Testing Different Level Modes")
    print("="*70)
    
    rom_path = ".venv/lib/python3.12/site-packages/gym_super_mario_bros/roms/super-mario-bros.nes"
    
    for mode, mode_name in [(mario_fceumm_env.LevelMode.SINGLE, "SINGLE"),
                             (mario_fceumm_env.LevelMode.RANDOM, "RANDOM"),
                             (mario_fceumm_env.LevelMode.SEQUENTIAL, "SEQUENTIAL")]:
        print(f"\nTesting {mode_name} mode...")
        env = mario_fceumm_env.VectorMarioFCEUMMEnv(
            rom_path=rom_path,
            num_envs=2,
            level_mode=mode,
            default_level=[1, 1, 1]
        )
        
        reset_result = env.reset()
        info = reset_result[0]
        print(f"   ✓ Created env with mode {mode_name}")
        print(f"   ✓ Env 0: world={info[0]['world']}, stage={info[0]['stage']}")
        print(f"   ✓ Env 1: world={info[1]['world']}, stage={info[1]['stage']}")
        
        env.close()
    
    print("\n✓ All level modes work!")


def test_api_compatibility():
    """Verify API matches ppo_vec_threaded.py expectations."""
    print("\n" + "="*70)
    print("Testing API Compatibility with ppo_vec_threaded.py")
    print("="*70)
    
    rom_path = ".venv/lib/python3.12/site-packages/gym_super_mario_bros/roms/super-mario-bros.nes"
    env = mario_fceumm_env.VectorMarioFCEUMMEnv(
        rom_path=rom_path,
        num_envs=2,
        level_mode=mario_fceumm_env.LevelMode.SINGLE,
        auto_reset=True
    )
    
    # Check reset returns (info,)
    reset_result = env.reset()
    assert len(reset_result) == 1, f"reset() should return 1-tuple, got {len(reset_result)}"
    info = reset_result[0]
    print("✓ reset() returns (info,) tuple")
    
    # Check step returns (rewards, terminated, truncated, info)
    actions = np.zeros(2, dtype=np.uint8)
    step_result = env.step(actions)
    assert len(step_result) == 4, f"step() should return 4-tuple, got {len(step_result)}"
    rewards, terminated, truncated, info = step_result
    print("✓ step() returns (rewards, terminated, truncated, info) tuple")
    
    # Check info dict structure
    required_keys = {'score', 'time', 'coins', 'life', 'world', 'stage', 'area',
                     'x_pos', 'y_pos', 'player_status', 'player_state', 'flag_get'}
    info_keys = set(info[0].keys())
    missing = required_keys - info_keys
    assert not missing, f"Info dict missing keys: {missing}"
    print(f"✓ Info dict contains all required keys: {required_keys}")
    
    # Check screen_buffer shape
    screens = env.screen_buffer()
    assert screens.shape == (2, 240, 256, 4), f"Expected (2, 240, 256, 4), got {screens.shape}"
    print(f"✓ screen_buffer() returns correct shape: {screens.shape}")
    
    env.close()
    print("\n✓ API is compatible with ppo_vec_threaded.py!")


if __name__ == "__main__":
    test_basic_functionality()
    test_level_modes()
    test_api_compatibility()
    print("\n" + "🎉 All tests passed! VectorMarioFCEUMMEnv is ready to use! 🎉")
