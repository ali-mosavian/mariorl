#!/usr/bin/env python3
"""
Play script: Load trained model weights and render the agent playing.

Usage:
    uv run python scripts/play.py --weights checkpoints/run/weights.pt --model ddqn
    uv run python scripts/play.py --weights checkpoints/run/weights.pt --model muzero --episodes 5
    uv run python scripts/play.py --weights checkpoints/run/weights.pt --model dreamer --level 1-1
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import click
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from mario_rl.environment.factory import create_mario_env


def load_model(
    model_type: str,
    weights_path: Path,
    device: torch.device,
) -> torch.nn.Module:
    """Load model from weights file.

    Args:
        model_type: One of "ddqn", "muzero", "dreamer"
        weights_path: Path to weights.pt file
        device: Device to load model on

    Returns:
        Loaded model in eval mode
    """
    if model_type == "ddqn":
        from mario_rl.models.ddqn import DoubleDQN, DDQNConfig

        cfg = DDQNConfig(input_shape=(4, 64, 64), num_actions=7)
        model = DoubleDQN(
            input_shape=cfg.input_shape,
            num_actions=cfg.num_actions,
            feature_dim=cfg.feature_dim,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        )

    elif model_type == "muzero":
        from mario_rl.models.muzero import MuZeroModel, MuZeroConfig

        cfg = MuZeroConfig(
            input_shape=(4, 64, 64),
            num_actions=7,
            latent_dim=256,
            num_simulations=50,
        )
        model = MuZeroModel(cfg)

    elif model_type == "dreamer":
        from mario_rl.models.dreamer import DreamerModel, DreamerConfig

        cfg = DreamerConfig(
            input_shape=(4, 64, 64),
            num_actions=7,
            latent_dim=256,
        )
        model = DreamerModel(
            input_shape=cfg.input_shape,
            num_actions=cfg.num_actions,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
        )

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Load weights
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model


def preprocess_obs(obs: np.ndarray, device: torch.device) -> torch.Tensor:
    """Preprocess observation for model input.

    Args:
        obs: Observation from environment (H, W, C) or (C, H, W)
        device: Device to move tensor to

    Returns:
        Preprocessed tensor (1, C, H, W) normalized to [0, 1]
    """
    # Ensure correct shape
    if obs.ndim == 3 and obs.shape[-1] == 4:
        # (H, W, C) -> (C, H, W)
        obs = np.transpose(obs, (2, 0, 1))

    # Convert to tensor and normalize
    obs_tensor = torch.from_numpy(obs).float().unsqueeze(0) / 255.0
    return obs_tensor.to(device)


@torch.no_grad()
def select_action(
    model: torch.nn.Module,
    obs: torch.Tensor,
    model_type: str,
    temperature: float = 0.1,
) -> int:
    """Select action using the model.

    Args:
        model: Trained model
        obs: Preprocessed observation
        model_type: Type of model
        temperature: Temperature for action selection (lower = more greedy)

    Returns:
        Selected action
    """
    if model_type == "ddqn":
        q_values = model(obs)
        return int(q_values.argmax(dim=1).item())

    elif model_type == "muzero":
        from mario_rl.learners.muzero import run_mcts

        # Use MCTS for action selection
        policy, value, _ = run_mcts(
            model,
            obs,
            num_simulations=25,  # Fewer sims for faster play
            temperature=temperature,
            add_noise=False,
        )
        return int(np.random.choice(len(policy), p=policy))

    elif model_type == "dreamer":
        # Use actor network for action selection
        # Encode observation to latent
        z = model.encode(obs)
        # Get action from actor
        action_logits = model.actor(z)
        action_probs = torch.softmax(action_logits / temperature, dim=-1)
        return int(torch.multinomial(action_probs, 1).item())

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def run_episode(
    env,
    model: torch.nn.Module,
    model_type: str,
    device: torch.device,
    temperature: float = 0.1,
    render_delay: float = 0.0,
    verbose: bool = True,
) -> dict:
    """Run a single episode with the trained model.

    Args:
        env: Mario environment
        model: Trained model
        model_type: Type of model
        device: Device for inference
        temperature: Action selection temperature
        render_delay: Delay between frames (seconds)
        verbose: Print episode progress

    Returns:
        Episode statistics
    """
    obs, info = env.reset()
    done = False
    truncated = False
    total_reward = 0.0
    steps = 0
    max_x = 0

    start_time = time.time()

    while not (done or truncated):
        # Preprocess and select action
        obs_tensor = preprocess_obs(obs, device)
        action = select_action(model, obs_tensor, model_type, temperature)

        # Step environment
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        max_x = max(max_x, info.get("x_pos", 0))

        # Render delay for visualization
        if render_delay > 0:
            time.sleep(render_delay)

        # Progress output
        if verbose and steps % 100 == 0:
            x_pos = info.get("x_pos", 0)
            print(f"  Step {steps}: x={x_pos}, reward={total_reward:.1f}", end="\r")

    elapsed = time.time() - start_time
    flag_get = info.get("flag_get", False)

    if verbose:
        status = "FLAG!" if flag_get else ("TIMEOUT" if truncated else "DEAD")
        print(f"  Episode done: {status}, steps={steps}, max_x={max_x}, "
              f"reward={total_reward:.1f}, time={elapsed:.1f}s")

    return {
        "reward": total_reward,
        "steps": steps,
        "max_x": max_x,
        "flag_get": flag_get,
        "time": elapsed,
    }


def parse_level(level_str: str) -> tuple[int, int] | str:
    """Parse level string like '1-1' or 'random'."""
    if level_str in ("random", "sequential"):
        return level_str
    parts = level_str.split("-")
    if len(parts) == 2:
        return (int(parts[0]), int(parts[1]))
    raise ValueError(f"Invalid level format: {level_str}")


@click.command()
@click.option(
    "--weights",
    "-w",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to model weights file (weights.pt)",
)
@click.option(
    "--model",
    "-m",
    type=click.Choice(["ddqn", "muzero", "dreamer"]),
    default="ddqn",
    help="Model type",
)
@click.option(
    "--episodes",
    "-n",
    default=3,
    help="Number of episodes to play",
)
@click.option(
    "--level",
    "-l",
    default="1-1",
    help="Level to play (e.g., '1-1', '4-2', 'random')",
)
@click.option(
    "--temperature",
    "-t",
    default=0.1,
    help="Action selection temperature (lower = more greedy)",
)
@click.option(
    "--delay",
    "-d",
    default=0.0,
    help="Delay between frames in seconds (for slow-mo)",
)
@click.option(
    "--device",
    default="cuda" if torch.cuda.is_available() else "cpu",
    help="Device to run on",
)
@click.option(
    "--no-render",
    is_flag=True,
    help="Disable rendering (just run episodes)",
)
def main(
    weights: Path,
    model: str,
    episodes: int,
    level: str,
    temperature: float,
    delay: float,
    device: str,
    no_render: bool,
) -> None:
    """Play Super Mario Bros with a trained model."""
    print(f"Loading {model} model from {weights}")
    print(f"Device: {device}, Level: {level}, Episodes: {episodes}")
    print(f"Temperature: {temperature}, Render: {not no_render}")
    print()

    # Load model
    device_obj = torch.device(device)
    trained_model = load_model(model, weights, device_obj)

    # Parse level
    level_spec = parse_level(level)

    # Create environment
    env = create_mario_env(
        level=level_spec,
        render_frames=not no_render,
        lz4_compress=False,  # Don't need compression for play
    )

    # Run episodes
    results = []
    try:
        for ep in range(episodes):
            print(f"Episode {ep + 1}/{episodes}:")
            stats = run_episode(
                env,
                trained_model,
                model,
                device_obj,
                temperature=temperature,
                render_delay=delay,
            )
            results.append(stats)
            print()

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        env.close()

    # Summary
    if results:
        print("=" * 50)
        print("Summary:")
        avg_reward = np.mean([r["reward"] for r in results])
        avg_x = np.mean([r["max_x"] for r in results])
        flags = sum(r["flag_get"] for r in results)
        print(f"  Episodes: {len(results)}")
        print(f"  Avg Reward: {avg_reward:.1f}")
        print(f"  Avg Max X: {avg_x:.0f}")
        print(f"  Flags: {flags}/{len(results)}")


if __name__ == "__main__":
    main()
