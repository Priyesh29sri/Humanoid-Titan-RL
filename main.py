"""
main.py
=======
The central entry point for the GAIL Humanoid Locomotion Project.

WHAT IT DOES:
  Parses command line arguments to execute specific project components:
  1. Train    (--train)
  2. Evaluate (--eval)
  3. Plot     (--plot)
  4. Video    (--video)

EXAMPLES:
  venv/bin/python main.py --train            (Start a fresh GAIL training session)
  venv/bin/python main.py --plot             (Parse the logs and save dashboard.png)
  venv/bin/python main.py --video            (Render a high-quality MP4 of the robot)
"""

import argparse
import os

def run_train(resume_checkpoint=None):
    """Execute the full GAIL training loop."""
    # Safety feature: Ensure dummy expert data exists
    if not os.path.exists("data/expert_trajectories.npz"):
        from utils.expert_data import generate_dummy_expert_data
        print("\n⚠️ No expert data found. Generating dummy expert data so pipeline runs.")
        generate_dummy_expert_data("data/expert_trajectories.npz", num_steps=20000)

    from training.gail_trainer import GAILTrainer
    import numpy as np
    
    trainer = GAILTrainer("config.yaml")

    if resume_checkpoint:
        trainer.config["training"]["resume_checkpoint"] = resume_checkpoint
        if os.path.exists(resume_checkpoint):
            trainer.policy.load(resume_checkpoint)
            print(f"\n[GAIL] ✅ Resuming policy from {resume_checkpoint}")
            rms_path = resume_checkpoint.replace("policy_step_", "obs_rms_step_").replace("policy_final.pt", "obs_rms_final.npz").replace(".pt", ".npz")
            if os.path.exists(rms_path):
                rms_data = np.load(rms_path)
                trainer.env.obs_rms.mean  = rms_data["mean"]
                trainer.env.obs_rms.var   = rms_data["var"]
                trainer.env.obs_rms.count = float(rms_data["count"][0])
                print(f"[GAIL] ✅ Resumed obs_rms stats from {rms_path}")
            else:
                print(f"⚠️ Warning: obs_rms file not found for {resume_checkpoint}")
        else:
            print(f"⚠️ Resume checkpoint {resume_checkpoint} not found! Starting from scratch.")

    trainer.train()


def run_plot():
    """Generates premium visualization dashboard."""
    import yaml
    from utils.plotting import plot_training_results
    
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    plot_training_results(config["paths"]["log_dir"], config["paths"]["plot_dir"])


def run_video(custom_checkpoint_path=None):
    """
    Evaluates the trained policy and renders an MP4 video of the Humanoid using imageio.

    THE KEY BUG THAT CAUSED FALLING:
        During training, the env builds a RunningMeanStd normalizer over millions of steps.
        The policy's weights are tuned to expect observations normalized by THOSE statistics.
        If we create a fresh env with mean=0, std=1, the policy sees completely alien inputs
        and falls instantly — even though it has a Mean Return of 86 in training!

        Fix: Load the saved obs_rms stats from the checkpoint folder. If not available,
        warm up the normalizer by running the policy for 5000 steps first.
    """
    import yaml
    import torch
    import numpy as np
    import imageio
    from env.humanoid_env import make_env, HumanoidEnv
    from models.policy import ActorCritic
    import gymnasium as gym
    import pybullet_envs_gymnasium

    print("\n🎬 Rendering MP4 Video...")

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    if custom_checkpoint_path:
        checkpoint_path = custom_checkpoint_path
    else:
        checkpoint_path = os.path.join(config["paths"]["checkpoint_dir"], "policy_final.pt")

    # --- Build the env with rgb_array render mode for video capture ---
    # Set high resolution (1080p)
    render_width, render_height = 1920, 1080
    raw_env = gym.make("HumanoidBulletEnv-v0", render_mode="rgb_array")
    
    # Access the underlying pybullet env to set resolution
    raw_env.unwrapped._render_width = render_width
    raw_env.unwrapped._render_height = render_height
    
    env = HumanoidEnv(config, render=False)
    env.env = raw_env

    # --- Load Model ---
    policy = ActorCritic(env.obs_dim, env.act_dim, config)
    if os.path.exists(checkpoint_path):
        policy.load(checkpoint_path)
        print(f"✅ Loaded checkpoint: {checkpoint_path}")
    else:
        print(f"⚠️ Warning: {checkpoint_path} not found. Rendering using RANDOM untrained policy!")

    # --- Load or Warm Up Observation Normalizer ---
    rms_path = checkpoint_path.replace("policy_step_", "obs_rms_step_").replace("policy_final.pt", "obs_rms_final.npz").replace(".pt", ".npz")
    rms_path = os.path.join(config["paths"]["checkpoint_dir"], os.path.basename(rms_path))

    if os.path.exists(rms_path):
        print(f"📊 Loading observation normalizer from: {rms_path}")
        rms_data = np.load(rms_path)
        env.obs_rms.mean  = rms_data["mean"]
        env.obs_rms.var   = rms_data["var"]
        env.obs_rms.count = float(rms_data["count"][0])
    else:
        WARMUP_STEPS = 80_000
        print(f"⚙️  Warming up normalizer for {WARMUP_STEPS:,} steps...")
        obs, _ = env.reset()
        for _ in range(WARMUP_STEPS):
            action, _, _ = policy.get_action(obs)
            obs, _, term, trunc, _ = env.step(action)
            if term or trunc: obs, _ = env.reset()

    # --- Record video ---
    frames = []
    obs, _ = env.reset()
    falls = 0

    # --- AESTHETIC UPGRADES ---
    import pybullet as p
    _p = env.unwrapped._p
    
    # Carbon fiber floor
    _p.changeVisualShape(0, -1, rgbaColor=[0.05, 0.05, 0.05, 1.0])

    # Sleek 'Neon-Cyborg' Robot
    num_joints = _p.getNumJoints(1)
    for j in range(-1, num_joints):
        if j == -1: # Torso
            _p.changeVisualShape(1, j, rgbaColor=[0.1, 0.1, 0.1, 1.0], specularColor=[1, 1, 1])
        else: # Limbs
            # Alternating neon colors
            color = [0.0, 1.0, 0.8, 1.0] if j % 2 == 0 else [1.0, 0.0, 0.5, 1.0]
            _p.changeVisualShape(1, j, rgbaColor=color, specularColor=[0.5, 0.5, 0.5])

    _p.configureDebugVisualizer(_p.COV_ENABLE_SHADOWS, 1)

    print(f"🎥 Recording 1080p Video (2000 frames)...")
    for i in range(2000):
        # Tracking Camera: Find the robot's current position to follow it
        pos, _ = _p.getBasePositionAndOrientation(1)
        _p.resetDebugVisualizerCamera(
            cameraDistance=2.5, 
            cameraYaw=45 + (i * 0.05), # Slight rotation for cinematic feel
            cameraPitch=-25, 
            cameraTargetPosition=[pos[0], pos[1], 1.0]
        )

        action, _, _ = policy.get_action(obs)
        obs, reward, terminated, truncated, _ = env.step(action)

        frame = env.env.render()
        frames.append(frame)

        if terminated or truncated:
            falls += 1
            obs, _ = env.reset()
            print(f"♻️  Robot fell at frame {i}, resetting...")

    # --- Save with high quality ---
    os.makedirs("logs/videos", exist_ok=True)
    video_path = "logs/videos/humanoid_evaluation_hd.mp4"
    imageio.mimsave(video_path, frames, fps=60, quality=9)
    print(f"\n✅ HD Video saved to: {video_path}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GAIL Humanoid Locomotion")
    parser.add_argument("--train", action="store_true", help="Launch GAIL Training")
    parser.add_argument("--plot", action="store_true", help="Generate Data visual dashboard from logs")
    parser.add_argument("--video", action="store_true", help="Render MP4 simulation of policy")
    parser.add_argument("--checkpoint", type=str, default="", help="Specific checkpoint path for video or resume (optional)")
    
    args = parser.parse_args()

    # If no arguments provided, show help
    if not (args.train or args.plot or args.video):
        parser.print_help()
    else:
        if args.train:
            run_train(resume_checkpoint=args.checkpoint if args.checkpoint else None)
        if args.plot:
            run_plot()
        if args.video:
            run_video(custom_checkpoint_path=args.checkpoint if args.checkpoint else None)
