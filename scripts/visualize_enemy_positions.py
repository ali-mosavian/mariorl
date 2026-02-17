#!/usr/bin/env python3
"""
Visualize ground truth positions for Mario and enemies from the game.

This script runs the agent through several episodes and captures frames
to verify that the enemy position data from the game's RAM is correct.

Also overlays model-predicted heatmaps if an auxiliary encoder is available.
"""

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path

from mario_rl.environment.factory import create_mario_env
from mario_rl.models.ddqn import DoubleDQN

# Import encoders and helper functions from training script
import sys
sys.path.insert(0, str(Path(__file__).parent))
from train_auxiliary_encoder import AuxiliaryEncoder, SimplePositionEncoder, create_target_heatmap


def capture_episode_frames(
    env,
    policy_model: DoubleDQN | None,
    device: str,
    max_steps: int = 500,
    frame_size: int = 256,
) -> list[dict]:
    """Capture frames and position data from an episode."""
    import torch.nn.functional as F_resize
    
    frames = []
    state, info = env.reset()
    
    for step in range(max_steps):
        # Get action from policy
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            if policy_model is not None:
                if frame_size != 64:
                    policy_state = F_resize.interpolate(state_tensor, size=(64, 64), mode='bilinear', align_corners=False)
                else:
                    policy_state = state_tensor
                action = policy_model(policy_state).argmax(dim=-1).item()
            else:
                action = env.action_space.sample()
        
        next_state, reward, done, truncated, info = env.step(action)
        
        # Capture frame data - use NEXT state frame with NEXT info (both after step)
        frame_data = {
            "frame": next_state[-1].copy(),  # Frame AFTER step (matches info)
            "mario_x": info.get("screen_x", 80),
            "mario_y": info.get("screen_y", 176),
            "enemies": info.get("enemies", []),
            "num_enemies": len(info.get("enemies", [])),
            "x_pos": info.get("x_pos", 0),
            "step": step,
        }
        frames.append(frame_data)
        
        state = next_state
        if done or truncated:
            break
    
    return frames


def visualize_frames(
    frames: list[dict],
    save_path: str,
    num_samples: int = 16,
    frame_size: int = 256,
    encoder: AuxiliaryEncoder | SimplePositionEncoder | None = None,
    device: str = "cpu",
):
    """Visualize selected frames with Mario and enemy positions marked, plus heatmaps or predictions."""
    
    # Detect model type
    is_simple_model = isinstance(encoder, SimplePositionEncoder) if encoder else False
    
    # Separate frames with and without enemies
    with_enemies = [f for f in frames if f["num_enemies"] > 0]
    without_enemies = [f for f in frames if f["num_enemies"] == 0]
    
    print(f"  Total frames: {len(frames)}")
    print(f"  Frames with enemies: {len(with_enemies)}")
    print(f"  Frames without enemies: {len(without_enemies)}")
    
    # Select diverse samples
    selected = []
    
    # Half with enemies (varied counts)
    if with_enemies:
        # Sort by num_enemies and pick evenly
        with_enemies_sorted = sorted(with_enemies, key=lambda x: x["num_enemies"])
        indices = np.linspace(0, len(with_enemies_sorted) - 1, min(num_samples // 2, len(with_enemies_sorted)), dtype=int)
        for i in indices:
            selected.append(with_enemies_sorted[i])
    
    # Half without enemies (from different parts of the episode)
    if without_enemies:
        indices = np.linspace(0, len(without_enemies) - 1, min(num_samples // 2, len(without_enemies)), dtype=int)
        for i in indices:
            selected.append(without_enemies[i])
    
    # Fill remaining with random samples
    remaining = num_samples - len(selected)
    if remaining > 0 and len(frames) > len(selected):
        extra_indices = np.random.choice(len(frames), size=min(remaining, len(frames)), replace=False)
        for i in extra_indices:
            if frames[i] not in selected:
                selected.append(frames[i])
                if len(selected) >= num_samples:
                    break
    
    # Layout: 4 rows per sample when showing heatmaps
    # Row 1: Frame + GT markers
    # Row 2: GT Mario target heatmap (what we train towards)
    # Row 3: GT Enemy target heatmap (what we train towards)  
    # Row 4: Model predictions (if encoder available)
    cols = 4
    rows_per_sample = 4 if encoder is not None else 3  # Always show GT heatmaps now
    total_rows = ((len(selected) + cols - 1) // cols) * rows_per_sample
    fig, axes = plt.subplots(total_rows, cols, figsize=(cols * 3.5, total_rows * 2.5))
    axes = axes.reshape(total_rows, cols)
    
    # Create custom colormaps for heatmaps
    mario_cmap = LinearSegmentedColormap.from_list("mario", ["black", "lime", "yellow"])
    enemy_cmap = LinearSegmentedColormap.from_list("enemy", ["black", "cyan", "magenta"])
    gt_mario_cmap = LinearSegmentedColormap.from_list("gt_mario", ["black", "green", "white"])
    gt_enemy_cmap = LinearSegmentedColormap.from_list("gt_enemy", ["black", "blue", "white"])
    
    for i, frame_data in enumerate(selected):
        frame = frame_data["frame"]
        h, w = frame.shape
        scale_x = w / 256.0
        scale_y = h / 240.0
        
        # Get row and column for this sample
        sample_row = (i // cols) * rows_per_sample
        col = i % cols
        
        # Row 1: Frame with ground truth markers
        ax_frame = axes[sample_row, col]
        ax_frame.imshow(frame, cmap="gray")
        
        # Mark Mario position (green circle)
        mario_x = frame_data["mario_x"] * scale_x
        mario_y = frame_data["mario_y"] * scale_y
        ax_frame.scatter([mario_x], [mario_y], facecolors='none', edgecolors='lime', 
                       s=150, marker='o', linewidths=2)
        
        # Mark enemy positions (cyan squares)
        for enemy in frame_data["enemies"]:
            ex = enemy["x"] * scale_x
            ey = enemy["y"] * scale_y
            ax_frame.scatter([ex], [ey], facecolors='none', edgecolors='cyan', 
                           s=100, marker='s', linewidths=2)
        
        ax_frame.set_title(
            f"Step {frame_data['step']} | Mario: ({frame_data['mario_x']:.0f}, {frame_data['mario_y']:.0f})\n"
            f"Enemies: {frame_data['num_enemies']}",
            fontsize=7
        )
        ax_frame.axis('off')
        
        # Create GT target heatmaps using create_target_heatmap
        mario_pos_x = torch.tensor([[frame_data["mario_x"]]], dtype=torch.float32)
        mario_pos_y = torch.tensor([[frame_data["mario_y"]]], dtype=torch.float32)
        mario_active = torch.tensor([[True]])
        
        gt_mario_heatmap = create_target_heatmap(
            mario_pos_x, mario_pos_y, mario_active, 
            heatmap_size=16, sigma=1.5
        )[0, 0].numpy()  # (16, 16)
        
        # Enemy GT heatmap
        enemies = frame_data["enemies"]
        if enemies:
            enemy_xs = torch.tensor([[e["x"] for e in enemies] + [0.0] * (5 - len(enemies))], dtype=torch.float32)
            enemy_ys = torch.tensor([[e["y"] for e in enemies] + [0.0] * (5 - len(enemies))], dtype=torch.float32)
            enemy_active = torch.tensor([[True] * len(enemies) + [False] * (5 - len(enemies))])
        else:
            enemy_xs = torch.tensor([[0.0] * 5], dtype=torch.float32)
            enemy_ys = torch.tensor([[0.0] * 5], dtype=torch.float32)
            enemy_active = torch.tensor([[False] * 5])
        
        gt_enemy_heatmap = create_target_heatmap(
            enemy_xs, enemy_ys, enemy_active,
            heatmap_size=16, sigma=1.5
        )[0, 0].numpy()  # (16, 16)
        
        # Row 2: GT Mario target heatmap (what we train towards)
        ax_gt_mario = axes[sample_row + 1, col]
        ax_gt_mario.imshow(frame, cmap="gray", alpha=0.7)
        
        gt_mario_resized = np.array(
            F.interpolate(
                torch.tensor(gt_mario_heatmap).unsqueeze(0).unsqueeze(0),
                size=(h, w), mode='bilinear', align_corners=False
            )[0, 0]
        )
        ax_gt_mario.imshow(gt_mario_resized, cmap=gt_mario_cmap, alpha=0.5, vmin=0)
        ax_gt_mario.scatter([mario_x], [mario_y], facecolors='none', edgecolors='lime', 
                          s=80, marker='o', linewidths=2)
        ax_gt_mario.set_title(f"GT Mario Target\n(Gaussian @ {frame_data['mario_x']:.0f}, {frame_data['mario_y']:.0f})", fontsize=6)
        ax_gt_mario.axis('off')
        
        # Row 3: GT Enemy target heatmap
        ax_gt_enemy = axes[sample_row + 2, col]
        ax_gt_enemy.imshow(frame, cmap="gray", alpha=0.7)
        
        gt_enemy_resized = np.array(
            F.interpolate(
                torch.tensor(gt_enemy_heatmap).unsqueeze(0).unsqueeze(0),
                size=(h, w), mode='bilinear', align_corners=False
            )[0, 0]
        )
        ax_gt_enemy.imshow(gt_enemy_resized, cmap=gt_enemy_cmap, alpha=0.5, vmin=0)
        for enemy in enemies:
            ex = enemy["x"] * scale_x
            ey = enemy["y"] * scale_y
            ax_gt_enemy.scatter([ex], [ey], facecolors='none', edgecolors='cyan', 
                              s=60, marker='s', linewidths=2)
        ax_gt_enemy.set_title(f"GT Enemy Target\n({len(enemies)} enemies)", fontsize=6)
        ax_gt_enemy.axis('off')
        
        # Row 4: Model predictions (if encoder available)
        if encoder is not None:
            # Get predictions from encoder
            frame_stack = np.stack([frame] * 4, axis=0)  # (4, H, W)
            frame_tensor = torch.tensor(frame_stack, dtype=torch.float32).unsqueeze(0).to(device)
            
            if frame_size != 256:
                frame_tensor = F.interpolate(frame_tensor, size=(256, 256), mode='bilinear', align_corners=False)
            
            ax_pred = axes[sample_row + 3, col]
            ax_pred.imshow(frame, cmap="gray", alpha=0.7)
            
            with torch.no_grad():
                preds = encoder(frame_tensor)
                pred_mario_x = preds["screen_x"].squeeze().item()
                pred_mario_y = preds["screen_y"].squeeze().item()
            
            if is_simple_model:
                # Simple model: direct position predictions with enemy_active flags
                enemy_active = preds["enemy_active"][0].cpu().numpy()  # (5,)
                enemy_x_preds = preds["enemy_x"][0].cpu().numpy()  # (5,)
                enemy_y_preds = preds["enemy_y"][0].cpu().numpy()  # (5,)
                pred_num_enemies = int((enemy_active > 0.5).sum())
                
                # Mark GT Mario position (green circle)
                ax_pred.scatter([mario_x], [mario_y], facecolors='none', edgecolors='lime', 
                              s=80, marker='o', linewidths=2)
                
                # Mark predicted Mario position (red X)
                pred_mx = pred_mario_x * scale_x
                pred_my = pred_mario_y * scale_y
                ax_pred.scatter([pred_mx], [pred_my], c='red', s=80, marker='x', linewidths=2)
                
                # Mark GT enemy positions (cyan squares)
                for enemy in enemies:
                    ex = enemy["x"] * scale_x
                    ey = enemy["y"] * scale_y
                    ax_pred.scatter([ex], [ey], facecolors='none', edgecolors='cyan', 
                                  s=60, marker='s', linewidths=2)
                
                # Mark predicted enemy positions (magenta X for active slots)
                for slot_idx in range(5):
                    if enemy_active[slot_idx] > 0.5:
                        px = enemy_x_preds[slot_idx] * scale_x
                        py = enemy_y_preds[slot_idx] * scale_y
                        # Color intensity based on confidence
                        conf = enemy_active[slot_idx]
                        ax_pred.scatter([px], [py], c='magenta', s=60, marker='x', 
                                       linewidths=2, alpha=conf)
                        # Show confidence
                        ax_pred.annotate(f'{conf:.0%}', (px, py), fontsize=5, color='magenta',
                                        xytext=(3, 3), textcoords='offset points')
                
                err_x = abs(pred_mario_x - frame_data["mario_x"])
                err_y = abs(pred_mario_y - frame_data["mario_y"])
                ax_pred.set_title(f"Simple Model Pred\nMErr: ({err_x:.0f}, {err_y:.0f})px, nE={pred_num_enemies} (GT:{len(enemies)})", fontsize=6)
            else:
                # Heatmap model: show heatmaps overlaid
                pred_mario_heatmap = preds["mario_heatmap"][0, 0].cpu().numpy()
                pred_enemy_heatmap = preds["enemy_heatmap"][0, 0].cpu().numpy()
                pred_num_enemies = preds["num_enemies"].argmax(dim=-1).item()
                
                # Softmax for visualization
                pred_mario_softmax = np.exp(pred_mario_heatmap) / np.exp(pred_mario_heatmap).sum()
                pred_enemy_softmax = np.exp(pred_enemy_heatmap) / np.exp(pred_enemy_heatmap).sum()
                
                # Show both Mario and Enemy predictions overlaid
                pred_mario_resized = np.array(
                    F.interpolate(
                        torch.tensor(pred_mario_softmax).unsqueeze(0).unsqueeze(0),
                        size=(h, w), mode='bilinear', align_corners=False
                    )[0, 0]
                )
                pred_enemy_resized = np.array(
                    F.interpolate(
                        torch.tensor(pred_enemy_softmax).unsqueeze(0).unsqueeze(0),
                        size=(h, w), mode='bilinear', align_corners=False
                    )[0, 0]
                )
                
                # Combine: Mario in green channel, Enemy in blue channel
                combined = np.zeros((h, w, 3))
                combined[:, :, 1] = pred_mario_resized / pred_mario_resized.max() if pred_mario_resized.max() > 0 else 0  # Green for Mario
                combined[:, :, 2] = pred_enemy_resized / pred_enemy_resized.max() if pred_enemy_resized.max() > 0 else 0  # Blue for Enemy
                ax_pred.imshow(combined, alpha=0.5)
                
                # Mark GT positions
                ax_pred.scatter([mario_x], [mario_y], facecolors='none', edgecolors='lime', 
                              s=80, marker='o', linewidths=2)
                pred_mx = pred_mario_x * scale_x
                pred_my = pred_mario_y * scale_y
                ax_pred.scatter([pred_mx], [pred_my], c='red', s=80, marker='x', linewidths=2)
                
                for enemy in enemies:
                    ex = enemy["x"] * scale_x
                    ey = enemy["y"] * scale_y
                    ax_pred.scatter([ex], [ey], facecolors='none', edgecolors='cyan', 
                                  s=60, marker='s', linewidths=2)
                
                err_x = abs(pred_mario_x - frame_data["mario_x"])
                err_y = abs(pred_mario_y - frame_data["mario_y"])
                ax_pred.set_title(f"Heatmap Model Pred\nErr: ({err_x:.0f}, {err_y:.0f})px, nE={pred_num_enemies}", fontsize=6)
            
            ax_pred.axis('off')
    
    # Hide unused axes
    for row_idx in range(total_rows):
        for col_idx in range(cols):
            sample_idx = (row_idx // rows_per_sample) * cols + col_idx
            if sample_idx >= len(selected):
                axes[row_idx, col_idx].axis('off')
    
    # Add legend
    handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='none', 
                   markeredgecolor='lime', markersize=10, markeredgewidth=2, label='Mario (GT)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='none', 
                   markeredgecolor='cyan', markersize=10, markeredgewidth=2, label='Enemy (GT)'),
    ]
    if encoder is not None:
        handles.append(plt.Line2D([0], [0], marker='x', color='red', markerfacecolor='red', 
                       markeredgecolor='red', markersize=10, markeredgewidth=2, label='Mario (Pred)'))
        if is_simple_model:
            handles.append(plt.Line2D([0], [0], marker='x', color='magenta', markerfacecolor='magenta', 
                           markeredgecolor='magenta', markersize=10, markeredgewidth=2, label='Enemy (Pred)'))
    fig.legend(handles=handles, loc='upper right', fontsize=9)
    
    title = "GT Target Heatmaps" + (" vs Model Predictions" if encoder else "")
    plt.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {save_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frame_size = 256
    
    print("=" * 60)
    print("VISUALIZE ENEMY POSITIONS FROM GAME DATA")
    print("=" * 60)
    
    # Load policy
    checkpoint_path = Path("checkpoint_100000.pt")
    policy_model = None
    if checkpoint_path.exists():
        print(f"Loading policy from {checkpoint_path}...")
        policy_model = DoubleDQN(input_shape=(4, 64, 64), num_actions=7)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if "online_state_dict" in checkpoint:
            policy_model.load_state_dict(checkpoint["online_state_dict"])
        elif "model_state_dict" in checkpoint:
            policy_model.load_state_dict(checkpoint["model_state_dict"])
        else:
            policy_model.load_state_dict(checkpoint)
        policy_model.to(device)
        policy_model.eval()
        print("Policy loaded!")
    else:
        print("No policy checkpoint found, using random actions")
    
    # Load encoder for visualization (try simple model first, then heatmap model)
    encoder_configs = [
        # (path, model_class, model_type_name)
        (Path("/tmp/simple_active_15k.pt"), SimplePositionEncoder, "SimplePositionEncoder"),
        (Path("/tmp/simple_with_active.pt"), SimplePositionEncoder, "SimplePositionEncoder"),
        (Path("/tmp/aux_cnn_256.pt"), AuxiliaryEncoder, "AuxiliaryEncoder"),
    ]
    encoder = None
    for encoder_path, model_class, model_type_name in encoder_configs:
        if encoder_path.exists():
            print(f"Trying to load {model_type_name} from {encoder_path}...")
            try:
                encoder_checkpoint = torch.load(encoder_path, map_location=device, weights_only=True)
                
                # Handle different checkpoint formats
                if "model_state_dict" in encoder_checkpoint:
                    encoder_state = encoder_checkpoint["model_state_dict"]
                    latent_dim = encoder_checkpoint.get("latent_dim", 128)
                else:
                    encoder_state = encoder_checkpoint
                    latent_dim = 128
                
                encoder = model_class(latent_dim=latent_dim, input_size=256, num_frames=4)
                encoder.load_state_dict(encoder_state)
                encoder.to(device)
                encoder.eval()
                print(f"{model_type_name} loaded successfully!")
                break
            except Exception as e:
                print(f"  Failed to load encoder: {e}")
                encoder = None
    
    if encoder is None:
        print("No compatible encoder found, will show only ground truth positions")
    
    # Test on several levels
    levels = [
        (1, 1),  # Classic first level
        (1, 2),  # Underground
        (2, 1),  # With Koopas
        (3, 1),  # With Hammer Bros
        (4, 1),  # More enemies
        (8, 2),  # Lakitu level (from the image)
    ]
    
    all_frames = []
    
    for world, level in levels:
        print(f"\nCapturing from World {world}-{level}...")
        try:
            env = create_mario_env(level=(world, level), frame_size=frame_size)
            frames = capture_episode_frames(env, policy_model, device, max_steps=300, frame_size=frame_size)
            all_frames.extend(frames)
            env.close()
            print(f"  Captured {len(frames)} frames")
        except Exception as e:
            print(f"  Error: {e}")
    
    print(f"\nTotal frames captured: {len(all_frames)}")
    
    # Analyze enemy data
    enemy_counts = [f["num_enemies"] for f in all_frames]
    print(f"Enemy count distribution: min={min(enemy_counts)}, max={max(enemy_counts)}, "
          f"mean={np.mean(enemy_counts):.1f}")
    
    # Check for suspicious enemy positions
    suspicious = 0
    for f in all_frames:
        for enemy in f["enemies"]:
            x, y = enemy["x"], enemy["y"]
            # Check if position is outside reasonable screen bounds
            if x < 0 or x > 256 or y < 0 or y > 240:
                suspicious += 1
    print(f"Suspicious enemy positions (outside screen): {suspicious}")
    
    # Visualize with heatmaps if encoder available
    save_path = "/tmp/enemy_positions_with_heatmaps.png"
    visualize_frames(
        all_frames, 
        save_path, 
        num_samples=8 if encoder else 16,  # Fewer samples when showing heatmaps (takes more space)
        frame_size=frame_size,
        encoder=encoder,
        device=device,
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
