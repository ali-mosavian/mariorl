#!/usr/bin/env python3
"""Visualize CNN + Self-Attention architecture.

Shows:
1. Input frame
2. Feature maps after each conv layer (4 layers)
3. Self-attention importance map (4×4)
4. Q-values
"""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from mario_rl.environment.factory import create_mario_env
from mario_rl.agent.ddqn_net import DoubleDQN


ACTION_NAMES = ["NOOP", "→", "→+A", "→+B", "→+A+B", "A", "←"]


def load_latest_weights(checkpoint_path: Path, device: str = "cuda"):
    """Load weights from checkpoint file."""
    print(f"Loading from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    
    # Detect architecture from state dict
    # New architecture has conv1, conv2, conv3, conv4
    has_conv4 = "online.backbone.conv4.weight" in state_dict
    
    # Detect flat size from layer_norm
    ln_key = "online.backbone.layer_norm.weight"
    if ln_key in state_dict:
        ln_size = state_dict[ln_key].shape[0]
        # New arch: 4×4×32 = 512, Old arch: 4×4×64 = 1024
        input_size = 64  # Both use 64x64
    else:
        input_size = 64
    
    # Detect action history
    fc_key = "online.backbone.fc.weight"
    action_history_len = 0
    if fc_key in state_dict:
        fc_input = state_dict[fc_key].shape[1]
        # New arch: flat_size = 512, action_history adds 4*7=28
        flat_size = 512 if has_conv4 else 1024
        extra = fc_input - flat_size
        if extra > 0 and extra % 7 == 0:
            action_history_len = extra // 7
    
    # Detect danger prediction
    danger_key = "online.danger_head.2.weight"
    danger_prediction_bins = 16 if danger_key in state_dict else 0
    
    print(f"  Architecture: {'CNN+Attention (4 conv)' if has_conv4 else 'Nature DQN (3 conv)'}")
    print(f"  Input size: {input_size}×{input_size}")
    print(f"  Action history: {action_history_len}")
    print(f"  Danger bins: {danger_prediction_bins}")
    
    model = DoubleDQN(
        input_shape=(4, input_size, input_size),
        num_actions=7,
        action_history_len=action_history_len,
        danger_prediction_bins=danger_prediction_bins,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    return model, input_size, action_history_len


def get_conv_features_new_arch(model, state_tensor):
    """Extract features from 4-layer conv architecture."""
    features = []
    x = state_tensor
    backbone = model.online.backbone
    
    # Conv1: 64→32
    x = backbone.conv1(x)
    features.append(("conv1 (64→32)", x.detach().cpu().numpy()[0]))
    x = F.gelu(x)
    
    # Conv2: 32→16
    x = backbone.conv2(x)
    features.append(("conv2 (32→16)", x.detach().cpu().numpy()[0]))
    x = F.gelu(x)
    
    # Conv3: 16→8
    x = backbone.conv3(x)
    features.append(("conv3 (16→8)", x.detach().cpu().numpy()[0]))
    x = F.gelu(x)
    
    # Conv4: 8→4
    x = backbone.conv4(x)
    features.append(("conv4 (8→4)", x.detach().cpu().numpy()[0]))
    x = F.gelu(x)
    
    return features, x


def get_attention_map(model, state_tensor, action_hist=None):
    """Get attention importance map from forward pass."""
    with torch.no_grad():
        _ = model.online(state_tensor, action_hist)
    
    # Get attention map from backbone
    attn_map = model.online.backbone.get_attention_map()
    if attn_map is not None:
        return attn_map[0, 0].cpu().numpy()  # (4, 4)
    return None


def compute_saliency(model, state_tensor, action_idx, action_hist=None):
    """Compute saliency map for a specific action."""
    state_tensor = state_tensor.clone().requires_grad_(True)
    q_values = model.online(state_tensor, action_hist)
    q_action = q_values[0, action_idx]
    q_action.backward()
    
    saliency = state_tensor.grad.abs()
    saliency = saliency[0].max(dim=0)[0]  # Max over frames
    return saliency.detach().cpu().numpy()


def visualize_at_positions(
    model,
    env,
    device: str,
    positions: list[int],
    action_history_len: int,
    output_path: Path,
):
    """Visualize network at multiple X positions."""
    
    obs, _ = env.reset()
    action_history = torch.zeros(1, action_history_len, 7, device=device) if action_history_len > 0 else None
    
    collected = []
    done = False
    step = 0
    
    while not done and len(collected) < len(positions):
        state_tensor = torch.from_numpy(obs).float().unsqueeze(0).to(device) / 255.0
        
        with torch.no_grad():
            if action_history_len > 0:
                q_values = model.online(state_tensor, action_history)
            else:
                q_values = model.online(state_tensor)
        
        # Use epsilon-greedy with small epsilon for variety
        if np.random.random() < 0.1:
            action = np.random.randint(7)
        else:
            action = q_values.argmax(dim=1).item()
        
        # Get current X position from info
        obs_next, reward, terminated, truncated, info = env.step(action)
        x_pos = info.get("x_pos", 0)
        
        # Check if we should capture this position
        for target_x in positions:
            if abs(x_pos - target_x) < 20 and target_x not in [c["x"] for c in collected]:
                print(f"  Capturing at X={x_pos} (target={target_x})")
                
                # Get features
                conv_features, conv_out = get_conv_features_new_arch(model, state_tensor)
                
                # Get attention
                attn_map = get_attention_map(model, state_tensor, action_history)
                
                # Get Q-values
                with torch.no_grad():
                    q_vals = model.online(state_tensor, action_history)[0].cpu().numpy()
                
                # Get saliency for best action
                best_action = q_vals.argmax()
                saliency = compute_saliency(model, state_tensor, best_action, action_history)
                
                collected.append({
                    "x": target_x,
                    "actual_x": x_pos,
                    "frame": obs[-1],  # Last frame
                    "conv_features": conv_features,
                    "attention": attn_map,
                    "q_values": q_vals,
                    "best_action": best_action,
                    "saliency": saliency,
                })
                break
        
        # Update action history
        if action_history_len > 0:
            action_onehot = torch.zeros(1, 1, 7, device=device)
            action_onehot[0, 0, action] = 1.0
            action_history = torch.cat([action_history[:, 1:, :], action_onehot], dim=1)
        
        obs = obs_next
        done = terminated or truncated
        step += 1
        
        if step > 5000:
            print("  Max steps reached")
            break
    
    if not collected:
        print("No positions captured!")
        return
    
    # Create visualization
    n_positions = len(collected)
    fig = plt.figure(figsize=(20, 5 * n_positions))
    gs = gridspec.GridSpec(n_positions, 7, figure=fig, hspace=0.3, wspace=0.2)
    
    for row, data in enumerate(collected):
        # Col 0: Input frame + attention overlay
        ax = fig.add_subplot(gs[row, 0])
        ax.imshow(data["frame"], cmap="gray")
        if data["attention"] is not None:
            # Upsample attention to frame size
            attn_big = np.kron(data["attention"], np.ones((16, 16)))
            ax.imshow(attn_big, cmap="hot", alpha=0.4)
        ax.set_title(f"X={data['actual_x']}\n{ACTION_NAMES[data['best_action']]} Q={data['q_values'].max():.2f}")
        ax.axis("off")
        
        # Col 1-4: Conv features
        for i, (name, feats) in enumerate(data["conv_features"]):
            ax = fig.add_subplot(gs[row, 1 + i])
            # Show mean activation across channels
            mean_feat = feats.mean(axis=0)
            ax.imshow(mean_feat, cmap="viridis")
            ax.set_title(f"{name}\n{feats.shape[1]}×{feats.shape[2]}", fontsize=9)
            ax.axis("off")
        
        # Col 5: Attention map (4×4)
        ax = fig.add_subplot(gs[row, 5])
        if data["attention"] is not None:
            im = ax.imshow(data["attention"], cmap="hot", interpolation="nearest")
            ax.set_title(f"Attention\n4×4", fontsize=9)
            # Add grid lines
            for i in range(5):
                ax.axhline(i - 0.5, color="white", linewidth=0.5)
                ax.axvline(i - 0.5, color="white", linewidth=0.5)
            plt.colorbar(im, ax=ax, fraction=0.046)
        ax.axis("off")
        
        # Col 6: Q-values bar
        ax = fig.add_subplot(gs[row, 6])
        colors = ["red" if i == data["best_action"] else "steelblue" for i in range(7)]
        ax.barh(ACTION_NAMES, data["q_values"], color=colors)
        ax.set_xlabel("Q-Value")
        ax.axvline(0, color="black", linewidth=0.5)
    
    fig.suptitle("CNN + Self-Attention Visualization", fontsize=14, fontweight="bold")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {output_path}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Find a valid checkpoint (skip actively written ones)
    checkpoint_dir = Path("/home/alim/work/personal/mariorl/checkpoints")
    
    # Try checkpoints in reverse order, preferring checkpoint_*.pt files
    latest = None
    for ckpt_dir in sorted(checkpoint_dir.glob("ddqn_dist_*"), reverse=True):
        # First try checkpoint files (more stable than weights.pt)
        checkpoint_files = sorted(ckpt_dir.glob("checkpoint_*.pt"), reverse=True)
        for ckpt_file in checkpoint_files:
            try:
                torch.load(ckpt_file, map_location="cpu", weights_only=False)
                latest = ckpt_file
                print(f"Using checkpoint: {latest}")
                break
            except Exception as e:
                print(f"Skipping {ckpt_file.name}: {e}")
                continue
        if latest:
            break
        
        # Fall back to weights.pt
        weights_path = ckpt_dir / "weights.pt"
        if weights_path.exists():
            try:
                torch.load(weights_path, map_location="cpu", weights_only=False)
                latest = weights_path
                print(f"Using checkpoint: {latest}")
                break
            except Exception as e:
                print(f"Skipping {ckpt_dir.name}/weights.pt: {e}")
                continue
    
    if latest is None:
        raise FileNotFoundError("No valid checkpoint found")
    
    # Load model
    model, input_size, action_history_len = load_latest_weights(latest, device)
    
    # Create environment
    env = create_mario_env(
        level=(1, 1),
        action_history_len=action_history_len,
    )
    
    # Visualize at multiple positions
    positions = [200, 500, 1000, 1500, 2000, 2500, 3000]
    
    print(f"Collecting frames at X positions: {positions}")
    visualize_at_positions(
        model=model,
        env=env,
        device=device,
        positions=positions,
        action_history_len=action_history_len,
        output_path=Path("/home/alim/work/personal/mariorl/cnn_attention_viz.png"),
    )
    
    env.close()


if __name__ == "__main__":
    main()
