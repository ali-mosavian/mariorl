# VectorMarioFCEUMMEnv - Super Mario Bros Vectorized Environment

High-performance vectorized Super Mario Bros environment with FCEUMM backend.

## Features

- **Multi-threaded parallel execution**: Run multiple Mario environments in parallel worker threads
- **Game-specific logic**: Built-in RAM reading for Mario state (position, score, lives, etc.)
- **Auto-reset**: Automatically reset terminated environments
- **Level management**: Support for SINGLE, SEQUENTIAL, and RANDOM level modes
- **Gym-like API**: Compatible with `ppo_vec_threaded.py` and other RL training scripts
- **High performance**: ~5000+ FPS on 8-core CPU

## Installation

```bash
cd vendor/fceumm-env
make mario
```

This will build `mario_fceumm_env.cpython-312-x86_64-linux-gnu.so`.

## Quick Start

```python
import sys
sys.path.insert(0, "vendor/fceumm-env")

import numpy as np
import mario_fceumm_env

# Create environment
env = mario_fceumm_env.VectorMarioFCEUMMEnv(
    rom_path="path/to/super-mario-bros.nes",
    num_envs=8,
    level_mode=mario_fceumm_env.LevelMode.SINGLE,
    default_level=[1, 1, 1],  # World 1-1
    auto_reset=True
)

# Reset environment
(info,) = env.reset()
print(f"World: {info[0]['world']}, Stage: {info[0]['stage']}")

# Run episode
for _ in range(1000):
    # Random actions (uint8 NES controller bytes)
    actions = np.random.randint(0, 256, size=env.num_envs, dtype=np.uint8)
    
    # Step environment
    rewards, terminated, truncated, info = env.step(actions)
    
    # Access game state
    print(f"X position: {info[0]['x_pos']}, Score: {info[0]['score']}")
    
    if terminated.any():
        print(f"Episode(s) terminated!")

# Clean up
env.close()
```

## API Reference

### Constructor

```python
env = VectorMarioFCEUMMEnv(
    rom_path: str,              # Path to Super Mario Bros ROM file
    num_envs: int,              # Number of parallel environments
    level_mode: LevelMode = LevelMode.SINGLE,  # Level selection mode
    default_level: [int, int, int] = [1, 1, 1],  # [world, stage, area]
    auto_reset: bool = True,    # Auto-reset terminated environments
    death_penalty: float = -500.0,  # Reward penalty for death
    reward_min: float = -15.0,  # Minimum reward clipping
    reward_max: float = 15.0    # Maximum reward clipping
)
```

### Level Modes

- **`LevelMode.SINGLE`**: Play one specific level (set by `default_level`)
- **`LevelMode.SEQUENTIAL`**: Play levels in order (1-1, 1-2, ..., 8-4, then loop)
- **`LevelMode.RANDOM`**: Random level on each reset

### Methods

#### `reset() -> (info,)`

Reset all environments to their initial levels.

**Returns:**
- `info`: `dict[int, dict]` - Per-environment info dicts with game state

#### `step(actions: np.ndarray) -> (rewards, terminated, truncated, info)`

Step all environments in parallel.

**Args:**
- `actions`: `uint8[num_envs]` - NES controller bytes for each environment

**Returns:**
- `rewards`: `float32[num_envs]` - Rewards for each environment
- `terminated`: `bool[num_envs]` - Episode termination flags
- `truncated`: `bool[num_envs]` - Always False (not used in Mario)
- `info`: `dict[int, dict]` - Per-environment info dicts

**Info Dict Keys:**
- `score`: Current score (BCD decoded)
- `time`: Remaining time (BCD decoded)
- `coins`: Coin count (BCD decoded)
- `life`: Lives remaining
- `world`: Current world (1-8)
- `stage`: Current stage (1-4)
- `area`: Current area (1-5)
- `x_pos`: Mario's X position (in pixels)
- `y_pos`: Mario's Y position (in pixels)
- `player_status`: Mario's status (small=0, big=1, fire=2)
- `player_state`: Mario's state (normal=0x00, dying=0x0B, dead=0x06, etc.)
- `flag_get`: Whether Mario reached the flag

**Auto-Reset Behavior:**

If `auto_reset=True` and an environment terminates, the info dict will also include:
- `final_observation`: Screen buffer before reset
- `final_info`: Info dict before reset

#### `screen_buffer() -> np.ndarray`

Get stacked screen buffers for all environments.

**Returns:**
- `uint8[num_envs, 240, 256, 4]` - RGBX framebuffers (X is padding)

#### `collect_info() -> dict`

Collect info dictionaries for all environments (useful for debugging).

**Returns:**
- `dict[int, dict]` - Per-environment info dicts

#### `dump_state(idx: int) -> np.ndarray`

Save the full emulator state for environment `idx`.

**Returns:**
- `uint8[serialize_size]` - Serialized state

#### `load_state(idx: int, state: np.ndarray) -> None`

Load a previously saved state for environment `idx`.

**Args:**
- `state`: Serialized state from `dump_state()`

#### `close() -> None`

Close the environment and free resources.

### Properties

- `env.num_envs: int` - Number of parallel environments
- `env.level_mode: LevelMode` - Current level selection mode

## NES Controller Byte Format

Actions are `uint8` values representing NES controller button states:

| Bit | Button  |
|-----|---------|
| 0   | A       |
| 1   | B       |
| 2   | SELECT  |
| 3   | START   |
| 4   | UP      |
| 5   | DOWN    |
| 6   | LEFT    |
| 7   | RIGHT   |

**Examples:**
- `0x00` = No buttons pressed
- `0x80` = RIGHT only (move right)
- `0x01` = A only (jump)
- `0x81` = A + RIGHT (jump while moving right)

## Reward Computation

The reward for each step is computed as:

```
reward = x_reward + time_penalty + death_penalty
```

- **X reward**: Change in X position (filtered for large jumps from death)
- **Time penalty**: Change in remaining time (negative as time decreases)
- **Death penalty**: -500 (default) if Mario is dying or dead

Rewards are clipped to `[reward_min, reward_max]` (default: [-15, 15]).

## Performance

On an 8-core CPU (AMD Ryzen or Intel Core):

- **Single-threaded**: ~500 FPS per environment
- **8 environments**: ~4000-5000 FPS total (500 FPS per env)
- **16 environments**: ~5000-6000 FPS total (300-400 FPS per env)

Performance scales well up to the number of physical cores.

## Comparison with nes-py

| Feature | VectorMarioFCEUMMEnv (FCEUMM) | nes-py |
|---------|-------------------------------|--------|
| Backend | FCEUMM core | Custom NES core |
| Threading | Multi-threaded workers | Multi-threaded workers |
| Performance | ~5000+ FPS (8 envs) | ~4000-5000 FPS (8 envs) |
| Save/Load State | ✅ Full emulator state | ✅ Full emulator state |
| ROM Compatibility | Excellent (libretro core) | Good (custom core) |
| Game Logic | Ported from nes-py | Built-in |
| Python API | Gym-like (compatible) | Gym-like |

**Bottom Line:** VectorMarioFCEUMMEnv provides comparable or better performance with the proven FCEUMM core.

## Usage with Training Scripts

To use with your existing `ppo_vec_threaded.py`, simply replace the environment creation:

```python
# Before (nes-py):
from nes_py import VectorMarioEnv, LevelMode
env = VectorMarioEnv(num_envs=8, level_mode=LevelMode.SINGLE, ...)

# After (FCEUMM):
import sys
sys.path.insert(0, "vendor/fceumm-env")
import mario_fceumm_env

env = mario_fceumm_env.VectorMarioFCEUMMEnv(
    rom_path="path/to/super-mario-bros.nes",
    num_envs=8,
    level_mode=mario_fceumm_env.LevelMode.SINGLE,
    ...
)
```

The API is fully compatible!

## Troubleshooting

### Module not found

Ensure you add `vendor/fceumm-env` to your Python path:

```python
import sys
sys.path.insert(0, "vendor/fceumm-env")
import mario_fceumm_env
```

Or use `PYTHONPATH`:

```bash
PYTHONPATH=vendor/fceumm-env:$PYTHONPATH python3.12 your_script.py
```

### ROM not found

Provide the full path to your Super Mario Bros ROM:

```python
rom_path = ".venv/lib/python3.12/site-packages/gym_super_mario_bros/roms/super-mario-bros.nes"
```

### Segmentation fault

Ensure you call `env.close()` before exiting your program. Do not access the environment after calling `close()`.

## Architecture

```
mario_fceumm_env.so
├── VectorMarioFCEUMMEnv (Python API)
│   ├── VectorFCEUMMEmulator (Multi-threaded emulation)
│   │   ├── Worker threads (1 per environment)
│   │   ├── FCEUMM core (statically linked)
│   │   └── Lock-free synchronization
│   └── MarioGame (RAM reading & game logic)
│       ├── RAM address constants
│       ├── State queries (is_dying, flag_get, etc.)
│       └── Reward computation
```

## License

- **VectorMarioFCEUMMEnv**: MIT License (this wrapper)
- **FCEUMM core**: GPLv2 (libretro-fceumm)
- **Mario game logic**: Extracted from nes-py (MIT License)

## See Also

- [FCEUMM Core](../libretro-fceumm/)
- [VectorFCEUMMEmulator](README.md)
- [nes-py](https://github.com/Kautenja/nes-py)
