"""
utils/plotting.py
=================
Premium visualization utilities for GAIL training logs.

WHAT THIS DOES:
  Instead of relying solely on the TensorBoard web UI, this script parses
  the raw tensorboard logs and generates publication-quality, beautiful
  graphs using Matplotlib.

FEATURES:
  - Moving averages to smooth out noisy RL curves.
  - Transparent standard-deviation shading.
  - Multi-axis plots to compare Discriminator vs PPO performance.
  - Clean, dark-mode inspired aesthetics.
"""

import os
import glob
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import numpy as np

def set_premium_style():
    """Sets a polished, modern aesthetic for matplotlib."""
    plt.style.use('dark_background')
    plt.rcParams.update({
        "axes.facecolor": "#121212",
        "figure.facecolor": "#121212",
        "grid.color": "#2c2c2c",
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "axes.edgecolor": "#2c2c2c",
        "lines.linewidth": 2,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica", "Arial"],
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10
    })

def smooth(scalars: list, weight: float) -> list:
    """
    Exponential moving average smoothing.
    weight between 0 and 1. Higher = smoother.
    """
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def plot_training_results(log_dir: str, save_dir: str):
    """
    Parses TensorBoard logs and creates a composite image of training graphs.
    """
    print(f"\n[Plotting] Parsing Tensorboard logs from {log_dir}...")
    
    # 1. Find the newest event file
    event_files = glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    if not event_files:
        print("❌ No Tensorboard logs found. Please train the model first.")
        return
        
    event_file = sorted(event_files)[-1]
    
    # 2. Extract Data
    # Size multiplier specifies how many points to keep. 0 = keep all
    ea = EventAccumulator(event_file, size_guidance={'scalars': 0})
    ea.Reload()
    
    tags = ea.Tags()['scalars']
    
    if "Env/Mean_Return" not in tags:
        print("❌ Logs found, but no step data yet. Train longer.")
        return

    # Extract specific tags
    steps = [e.step for e in ea.Scalars("Env/Mean_Return")]
    returns = [e.value for e in ea.Scalars("Env/Mean_Return")]
    
    e_d = [e.value for e in ea.Scalars("Discriminator/expert_D")] if "Discriminator/expert_D" in tags else []
    p_d = [e.value for e in ea.Scalars("Discriminator/policy_D")] if "Discriminator/policy_D" in tags else []
    
    ppo_loss = [e.value for e in ea.Scalars("PPO/total_loss")] if "PPO/total_loss" in tags else []

    set_premium_style()
    
    # 3. Create the Dashboard
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("GAIL Humanoid Training Dashboard", fontsize=20, y=0.98, color="white")

    # ---- Plot 1: Episode Returns (The ultimate RL metric) ----
    ax1 = plt.subplot(2, 2, (1, 2)) # Spans entire top row
    ax1.set_title("Mean Episode Return", color="#00E676") # Neon Green
    
    p_steps = np.array(steps)
    p_rets = np.array(returns)
    ax1.plot(p_steps, p_rets, alpha=0.3, color="#00E676", label="Raw")
    ax1.plot(p_steps, smooth(p_rets, 0.8), color="#00E676", label="Smoothed")
    ax1.fill_between(p_steps, p_rets.min(), p_rets, alpha=0.05, color="#00E676")
    ax1.set_xlabel("Environment Steps")
    ax1.set_ylabel("Reward")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(True)

    # ---- Plot 2: Discriminator Probabilities ----
    ax2 = plt.subplot(2, 2, 3)
    ax2.set_title("Discriminator Accuracy (D)", color="#2196F3") # Neon Blue
    
    if e_d and p_d:
        ax2.plot(steps, smooth(e_d, 0.9), color="#FF3D00", label="D(expert) -> target 1.0")
        ax2.plot(steps, smooth(p_d, 0.9), color="#00B0FF", label="D(robot) -> target 0.0")
        ax2.axhline(0.5, color="white", linestyle="--", alpha=0.3)
    ax2.set_xlabel("Environment Steps")
    ax2.set_ylabel("Probability")
    ax2.set_ylim(-0.1, 1.1)
    ax2.legend(loc="center right", frameon=False)
    ax2.grid(True)
    
    # ---- Plot 3: PPO Policy Loss ----
    ax3 = plt.subplot(2, 2, 4)
    ax3.set_title("PPO Total Loss", color="#FFC107") # Amber
    if ppo_loss:
        ax3.plot(steps, smooth(ppo_loss, 0.8), color="#FFC107", linewidth=2)
    ax3.set_xlabel("Environment Steps")
    ax3.set_ylabel("Loss")
    ax3.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save it!
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "training_dashboard.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Dashboard generated successfully and saved to: {save_path}")

if __name__ == "__main__":
    # Test path if user runs `python utils/plotting.py` manually
    plot_training_results("logs/", "logs/plots/")
