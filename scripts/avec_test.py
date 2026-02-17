#!/usr/bin/env python
"""Simple vectorized DQN training script.

Uses gymnasium's SyncVectorEnv for parallel environment collection.
Much simpler than distributed training - single process, multiple envs.

Logs metrics compatible with the Streamlit dashboard.

Usage:
    uv run python scripts/avec_test.py --envs 4 --steps 100000
"""

import sys
import time
from pathlib import Path
from datetime import datetime
from collections import deque

import click
import torch
import numpy as np

from mario_rl.agent.ddqn_net import DoubleDQN
from mario_rl.core.types import Transition
from mario_rl.core.replay_buffer import ExperienceBuffer
from mario_rl.environment.factory import create_mario_env
from mario_rl.metrics.logger import MetricLogger
from mario_rl.metrics.schema import DDQNMetrics
from mario_rl.metrics.schema import CoordinatorMetrics


def log(msg: str) -> None:
    """Print and flush immediately."""
    print(msg)
    sys.stdout.flush()


def make_env(level: tuple, action_history_len: int):
    """Factory function for creating Mario env."""
    def _init():
        env = create_mario_env(level=level, action_history_len=action_history_len)
        return env.env  # Unwrap our wrapper to get gym env
    return _init




@click.command()
@click.option("--envs", "-n", default=4, help="Number of parallel environments")
@click.option("--steps", default=200_000, help="Total training steps")
@click.option("--lr", default=2.5e-4, help="Learning rate")
@click.option("--batch-size", default=32, help="Batch size")
@click.option("--gamma", default=0.99, help="Discount factor")
@click.option("--tau", default=0.001, help="Soft update coefficient")
@click.option("--buffer-size", default=100_000, help="Replay buffer size")
@click.option("--eps-start", default=1.0, help="Starting epsilon")
@click.option("--eps-end", default=0.05, help="Final epsilon")
@click.option("--per-alpha", default=0.6, help="PER alpha (0=uniform, 0.6=typical)")
@click.option("--per-beta-start", default=0.4, help="PER beta start (importance sampling)")
@click.option("--per-beta-end", default=1.0, help="PER beta end")
@click.option("--eps-decay", default=100_000, help="Epsilon decay steps")
@click.option("--train-freq", default=4, help="Train every N steps")
@click.option("--warmup", default=2000, help="Steps before training starts")
@click.option("--level", default="1,1", help="Level to train on (e.g. '1,1')")
@click.option("--save-dir", default="checkpoints", help="Save directory")
def main(
    envs: int,
    steps: int,
    lr: float,
    batch_size: int,
    gamma: float,
    tau: float,
    buffer_size: int,
    eps_start: float,
    eps_end: float,
    per_alpha: float,
    per_beta_start: float,
    per_beta_end: float,
    eps_decay: int,
    train_freq: int,
    warmup: int,
    level: str,
    save_dir: str,
) -> None:
    """Train DQN with vectorized environments."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Device: {device}")
    log(f"Environments: {envs}")
    log(f"Total steps: {steps:,}")

    # Parse level
    try:
        world, stage = map(int, level.split(","))
        level_tuple = (world, stage)
    except ValueError:
        level_tuple = (1, 1)
    log(f"Level: {level_tuple}")

    # Setup save dir (metrics stored directly in checkpoint dir, same as distributed training)
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    run_dir = Path(save_dir) / f"vec_dqn_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Initialize metric loggers (compatible with Streamlit dashboard)
    coord_logger = MetricLogger(
        source_id="coordinator",
        schema=CoordinatorMetrics,
        csv_path=run_dir / "coordinator.csv",
    )
    worker_logger = MetricLogger(
        source_id="worker_0",
        schema=DDQNMetrics,
        csv_path=run_dir / "worker_0.csv",
    )

    # Create vectorized environment with async (multiprocessing) for parallelism
    log("Creating async vectorized environment...")
    from gymnasium.vector import AsyncVectorEnv

    env_fns = [make_env(level_tuple, action_history_len=12) for _ in range(envs)]
    vec_env = AsyncVectorEnv(env_fns)
    log(f"Observation space: {vec_env.single_observation_space}")
    log(f"Action space: {vec_env.single_action_space}")

    # Get obs shape
    obs_shape = vec_env.single_observation_space.shape
    num_actions = vec_env.single_action_space.n

    # Create model (skip slow orthogonal init - use default PyTorch init)
    log("Creating model...")
    from mario_rl.agent.ddqn_net import set_skip_weight_init

    set_skip_weight_init(False)
    model = DoubleDQN(
        input_shape=obs_shape,
        num_actions=num_actions,
        action_history_len=12,
        danger_prediction_bins=0,
    ).to(device)
    set_skip_weight_init(False)
    log(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer (only online network params)
    params = [p for n, p in model.named_parameters() if n.startswith("online.")]
    optimizer = torch.optim.AdamW(params, lr=lr)

    # Replay buffer with PER (ExperienceBuffer has PER built-in when alpha > 0)
    buffer = ExperienceBuffer(
        capacity=buffer_size,
        obs_shape=obs_shape,
        alpha=per_alpha,
        epsilon=1e-6,
    )
    per_beta = per_beta_start  # Will anneal to per_beta_end
    log(f"PER enabled: alpha={per_alpha}, beta={per_beta_start}→{per_beta_end}")

    # Training state
    obs, _ = vec_env.reset()
    total_steps = 0
    train_step = 0
    episode_count = 0
    episode_rewards = np.zeros(envs)
    deaths = 0
    flags = 0
    weight_version = 0

    # Rolling stats
    reward_history: deque[float] = deque(maxlen=100)
    x_pos_history: deque[float] = deque(maxlen=100)
    loss_history: deque[float] = deque(maxlen=100)
    q_mean_history: deque[float] = deque(maxlen=100)
    td_error_history: deque[float] = deque(maxlen=100)
    grad_norm_history: deque[float] = deque(maxlen=100)
    speed_history: deque[float] = deque(maxlen=100)

    # Tracking for best x position
    best_x_ever = 0

    # Action distribution tracking
    action_counts = np.zeros(num_actions)

    log(f"\nSaving to: {run_dir}")
    log("=" * 60)
    log("Starting training...")
    start_time = time.time()

    while total_steps < steps:
        # Epsilon schedule
        progress = min(1.0, total_steps / eps_decay)
        epsilon = eps_start + progress * (eps_end - eps_start)

        # Select actions (vectorized) - use torch for consistency
        if torch.rand(1).item() < epsilon:
            actions = np.random.randint(0, num_actions, size=envs)
        else:
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).to(device)
                q_values = model(obs_t)
                actions = q_values.argmax(dim=1).cpu().numpy()

        # Track action distribution
        for a in actions:
            action_counts[a] += 1

        # Step all environments
        next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
        dones = np.logical_or(terminateds, truncateds)

        # Add to buffer (store each transition as a Transition object)
        for i in range(envs):
            transition = Transition(
                state=obs[i],
                action=int(actions[i]),
                reward=float(rewards[i]),
                next_state=next_obs[i],
                done=bool(dones[i]),
            )
            buffer.store(transition)

        # Track episode stats
        episode_rewards += rewards
        for i, done in enumerate(dones):
            if done:
                episode_count += 1
                ep_reward = episode_rewards[i]
                reward_history.append(ep_reward)

                # Get episode info from vectorized infos (values are arrays, one per env)
                x_pos = int(infos["x_pos"][i]) if "x_pos" in infos else 0
                game_time = int(infos["time"][i]) if "time" in infos else 400
                flag_get = bool(infos["flag_get"][i]) if "flag_get" in infos else False

                x_pos_history.append(x_pos)
                best_x_ever = max(best_x_ever, x_pos)

                # Calculate speed (x_pos / time_spent)
                time_spent = max(1, 400 - game_time)
                speed = x_pos / time_spent
                speed_history.append(speed)

                # Track deaths and flags
                if ep_reward < -10:
                    deaths += 1
                if flag_get:
                    flags += 1

                episode_rewards[i] = 0

        obs = next_obs
        total_steps += envs

        if total_steps % 1000 == 0:
            log(f"  ... {total_steps:,} steps")

        # Train
        if total_steps > warmup and total_steps % train_freq == 0 and buffer.size >= batch_size:
            # Anneal beta for importance sampling
            progress = min(1.0, total_steps / steps)
            per_beta = per_beta_start + progress * (per_beta_end - per_beta_start)

            # Sample with PER (returns tree_indices and importance weights)
            s, a, r, ns, d, _, _, _, tree_indices, weights = buffer.sample_per(batch_size, per_beta)

            # Move to device
            states = torch.from_numpy(s).to(device)
            actions_b = torch.from_numpy(a).to(device)
            rewards_b = torch.from_numpy(r).to(device)
            next_states = torch.from_numpy(ns).to(device)
            dones_b = torch.from_numpy(d).to(device)
            weights_t = torch.from_numpy(weights).to(device)

            # Compute Q values
            q_values = model(states)
            q_selected = q_values.gather(1, actions_b.unsqueeze(1)).squeeze(1)

            # Double DQN target
            with torch.no_grad():
                next_q_online = model(next_states)
                best_actions = next_q_online.argmax(dim=1)
                next_q_target = model(next_states, network="target")
                next_q_selected = next_q_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)
                targets = rewards_b + gamma * next_q_selected * (1 - dones_b)

            # Compute TD errors for priority updates
            td_errors = (q_selected - targets).abs().detach()

            # Weighted loss (importance sampling correction)
            element_wise_loss = torch.nn.functional.mse_loss(q_selected, targets, reduction="none")
            loss = (element_wise_loss * weights_t).mean()

            optimizer.zero_grad()
            loss.backward()

            # Compute grad norm before clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()

            # Update priorities based on TD errors
            buffer.update_priorities(tree_indices, td_errors.cpu().numpy())

            # Soft update target network
            model.soft_update(tau)
            train_step += 1
            weight_version += 1

            # Track training metrics
            loss_history.append(loss.item())
            q_mean_history.append(q_values.mean().item())
            td_error_history.append(td_errors.mean().item())
            grad_norm_history.append(grad_norm.item())

        # Log metrics every 1000 steps
        if total_steps % 1000 == 0:
            elapsed = time.time() - start_time
            sps = total_steps / elapsed

            # Compute rolling averages
            roll_reward = float(np.mean(reward_history)) if reward_history else 0.0
            roll_x = float(np.mean(x_pos_history)) if x_pos_history else 0.0
            roll_loss = float(np.mean(loss_history)) if loss_history else 0.0
            roll_q_mean = float(np.mean(q_mean_history)) if q_mean_history else 0.0
            roll_td_error = float(np.mean(td_error_history)) if td_error_history else 0.0
            roll_grad_norm = float(np.mean(grad_norm_history)) if grad_norm_history else 0.0
            roll_speed = float(np.mean(speed_history)) if speed_history else 0.0

            # Compute action entropy
            action_probs = action_counts / max(1, action_counts.sum())
            action_entropy = float(-np.sum(action_probs * np.log(action_probs + 1e-10)) / np.log(num_actions))
            action_dist_str = ",".join(f"{p*100:.1f}" for p in action_probs)

            # --- Log worker metrics ---
            worker_logger.count("episodes", 0)  # Set to current count
            worker_logger._counters["episodes"] = episode_count
            worker_logger._counters["steps"] = total_steps
            worker_logger._counters["deaths"] = deaths
            worker_logger._counters["flags"] = flags

            worker_logger.gauge("epsilon", epsilon)
            worker_logger.gauge("steps_per_sec", sps)
            worker_logger.gauge("x_pos", roll_x)
            worker_logger.gauge("best_x", roll_x)
            worker_logger.gauge("best_x_ever", best_x_ever)
            worker_logger.gauge("world", level_tuple[0])
            worker_logger.gauge("stage", level_tuple[1])
            worker_logger.gauge("buffer_size", buffer.size)
            worker_logger.gauge("per_beta", per_beta)
            worker_logger.gauge("q_max", float(np.max(q_mean_history)) if q_mean_history else 0.0)
            worker_logger.gauge("action_entropy", action_entropy)
            worker_logger.gauge("weight_version", weight_version)
            worker_logger.text("action_dist", action_dist_str)

            worker_logger.observe("reward", roll_reward)
            worker_logger.observe("loss", roll_loss)
            worker_logger.observe("q_mean", roll_q_mean)
            worker_logger.observe("td_error", roll_td_error)
            worker_logger.observe("grad_norm", roll_grad_norm)
            worker_logger.observe("speed", roll_speed)

            worker_logger.flush()

            # --- Log coordinator metrics ---
            coord_logger._counters["update_count"] = train_step
            coord_logger._counters["total_steps"] = total_steps
            coord_logger._counters["weight_version"] = weight_version
            coord_logger._counters["total_episodes"] = episode_count

            coord_logger.gauge("grads_per_sec", train_step / elapsed if elapsed > 0 else 0)
            coord_logger.gauge("learning_rate", lr)
            coord_logger.gauge("avg_reward", roll_reward)
            coord_logger.gauge("avg_speed", roll_speed)
            coord_logger.gauge("avg_loss", roll_loss)
            coord_logger.gauge("q_mean", roll_q_mean)
            coord_logger.gauge("td_error", roll_td_error)

            coord_logger.observe("loss", roll_loss)
            coord_logger.observe("grad_norm", roll_grad_norm)

            coord_logger.flush()

        # Console logging
        if total_steps % 5000 == 0:
            elapsed = time.time() - start_time
            sps = total_steps / elapsed

            roll_reward = float(np.mean(reward_history)) if reward_history else 0.0
            roll_x = float(np.mean(x_pos_history)) if x_pos_history else 0.0

            log(
                f"Steps: {total_steps:7,} | Episodes: {episode_count:4} | "
                f"Roll Reward: {roll_reward:7.1f} | Roll X: {roll_x:6.1f} | "
                f"Eps: {epsilon:.3f} | SPS: {sps:.0f} | Flags: {flags}"
            )

        # Save checkpoint periodically
        if total_steps % 50000 == 0:
            torch.save(model.state_dict(), run_dir / "weights.pt")

    # Final save
    torch.save(model.state_dict(), run_dir / "weights_final.pt")

    # Close loggers
    coord_logger.close()
    worker_logger.close()

    log("=" * 60)
    log("Training complete!")
    log(f"Final rolling reward: {np.mean(reward_history):.1f}")
    log(f"Final rolling x_pos: {np.mean(x_pos_history):.1f}")
    log(f"Saved to: {run_dir}")
    log(f"View metrics with: uv run streamlit run mario_rl/dashboard/app.py -- --checkpoint {run_dir}")

    vec_env.close()


if __name__ == "__main__":
    main()
