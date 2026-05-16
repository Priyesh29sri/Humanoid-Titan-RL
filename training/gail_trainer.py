"""
training/gail_trainer.py
========================
The master GAIL training loop orchestrator.

WHAT THIS DOES:
  1. Spawns the Robot Environment.
  2. Creates the Rollout Buffer and Expert Data Loader.
  3. Fills the buffer by letting the robot step through the environment.
  4. Swaps the native rewards with Discriminator rewards.
  5. Updates the Discriminator based on the newly collected data vs the Expert.
  6. Updates the Policy network via PPO.
  7. Handles Logging and Save/Load of models.
"""

import os
import yaml
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import tqdm

from env.humanoid_env import make_env
from models.policy import ActorCritic
from models.discriminator import Discriminator
from training.ppo_trainer import PPOTrainer
from utils.buffer import RolloutBuffer
from utils.expert_data import ExpertDataset

class GAILTrainer:
    def __init__(self, config_path: str = "config.yaml"):
        # ── 1. Load configuration ───────────────────────────────────────────
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)
            
        gail_cfg = self.config["gail"]
        train_cfg = self.config["training"]
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # ── 2. Create the Environment ───────────────────────────────────────
        self.env = make_env(config_path, render=False)
        obs_dim = self.env.obs_dim
        act_dim = self.env.act_dim

        # ── 3. Initialize Networks & Trainers ───────────────────────────────
        print("\n[GAIL] Initializing Networks...")
        self.policy = ActorCritic(obs_dim, act_dim, self.config)
        self.ppo_trainer = PPOTrainer(self.policy, self.config)
        
        # --- Resume Logic ---
        if self.config["training"].get("resume_checkpoint", ""):
            ckpt_path = self.config["training"]["resume_checkpoint"]
            if os.path.exists(ckpt_path):
                self.policy.load(ckpt_path)
                print(f"[GAIL] Resuming policy from {ckpt_path}")
                
                # Try to load obs_rms
                rms_path = ckpt_path.replace("policy_step_", "obs_rms_step_").replace("policy_final.pt", "obs_rms_final.npz").replace(".pt", ".npz")
                if os.path.exists(rms_path):
                    rms_data = np.load(rms_path)
                    self.env.obs_rms.mean  = rms_data["mean"]
                    self.env.obs_rms.var   = rms_data["var"]
                    self.env.obs_rms.count = float(rms_data["count"][0])
                    print(f"[GAIL] Resumed obs_rms stats from {rms_path}")
            else:
                print(f"⚠️ Resume checkpoint {ckpt_path} not found!")
        
        self.discriminator = Discriminator(obs_dim, act_dim, self.config)
        self.disc_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=gail_cfg["lr_discriminator"]
        )

        # ── 4. Storage & Datasets ───────────────────────────────────────────
        self.rollout_steps = train_cfg["rollout_steps"]
        self.total_timesteps = train_cfg["total_timesteps"]
        
        self.buffer = RolloutBuffer(obs_dim, act_dim, self.rollout_steps, 
                                    self.config["ppo"]["gamma"], self.config["ppo"]["lam"])
        
        # Load expert dataset
        expert_cfg = self.config.get("expert", {})
        if expert_cfg.get("use_phuma", False):
            from utils.expert_data import PHUMADataset
            self.expert_data = PHUMADataset(
                expert_cfg.get("phuma_data_path", "data/")
            )
        else:
            self.expert_data = ExpertDataset(
                expert_cfg["data_path"], 
                expert_cfg["num_trajectories"]
            )
        
        # ── 5. Logging ──────────────────────────────────────────────────────
        self.log_dir = self.config["paths"]["log_dir"]
        self.checkpoint_dir = self.config["paths"]["checkpoint_dir"]
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.writer = SummaryWriter(self.log_dir)
        
        self.disc_epochs = gail_cfg["disc_epochs"]
        self.disc_batch_size = gail_cfg["disc_batch_size"]

    def collect_rollouts(self, obs):
        """
        Runs the current policy in the environment to collect data.
        Returns the very last observation and done flag to compute GAE later.
        """
        self.env.disable_gail_reward() # Shut off GAIL interception entirely
        
        for step in range(self.rollout_steps):
            # 1. Ask Actor what to do
            action, log_prob, value = self.policy.get_action(obs)
            
            # 2. Step Environment
            next_obs, native_reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
            
            # 4. Save native reward directly to Buffer
            self.buffer.store(obs, action, native_reward, value, log_prob, done)
            
            # 5. Move to next state
            obs = next_obs
            
            if done:
                obs, _ = self.env.reset()
                
        # To compute Advantage accurately, get value of what happens exactly AFTER rollout
        last_value = self.policy.get_value(obs)
        self.buffer.compute_gae(last_value, last_done=False)
        
        return obs

    def update_discriminator(self):
        """Trains the discriminator using collected Policy data vs Expert data."""
        metrics = {"disc_loss": 0, "expert_D": 0, "policy_D": 0}
        num_updates = 0
        
        # The generator automatically gives us PPO data in shuffled batches
        for _ in range(self.disc_epochs):
            generator = self.buffer.get_batches(self.disc_batch_size)
            
            for p_obs, p_act, _, _, _ in generator:
                # Sample equally sized batch from Expert data
                current_batch_size = p_obs.size(0)
                e_obs, e_act = self.expert_data.sample(current_batch_size)
                
                # Compute Discriminator loss
                loss, info = self.discriminator.compute_disc_loss(e_obs, e_act, p_obs, p_act)
                
                # Gradient update
                self.disc_optimizer.zero_grad()
                loss.backward()
                self.disc_optimizer.step()
                
                # Accumulate metrics
                for k in metrics.keys():
                    metrics[k] += info[k]
                num_updates += 1
                
        # Average metrics
        for k in metrics.keys():
            metrics[k] /= num_updates
        return metrics

    def train(self):
        """The Main GAIL Overarching Loop"""
        print("\n" + "="*55)
        print("🚀 Starting GAIL Training...")
        print("="*55)

        obs, _ = self.env.reset()
        num_updates = self.total_timesteps // self.rollout_steps
        
        # TQDM Progress bar
        pbar = tqdm.tqdm(total=self.total_timesteps, desc="Training")
        
        for update in range(1, num_updates + 1):
            
            # ── 1. Data Collection ─────────────────────────────────────────
            obs = self.collect_rollouts(obs)
            
            # ── 2. Train Discriminator ─────────────────────────────────────
            # disc_metrics = self.update_discriminator()
            disc_metrics = {"disc_loss": 0, "expert_D": 0, "policy_D": 0}
            
            # ── 3. Train Policy (PPO) ──────────────────────────────────────
            ppo_metrics = self.ppo_trainer.update(self.buffer)
            
            self.buffer.clear()
            
            # ── 4. Logging ─────────────────────────────────────────────────
            global_step = update * self.rollout_steps
            pbar.update(self.rollout_steps)
            
            # Log to Tensorboard
            self.writer.add_scalar("Env/Mean_Return", self.env.mean_return, global_step)
            for k, v in ppo_metrics.items():
                self.writer.add_scalar(f"PPO/{k}", v, global_step)
            for k, v in disc_metrics.items():
                self.writer.add_scalar(f"Discriminator/{k}", v, global_step)
                
            # Log to console periodically
            if update % self.config["training"]["log_interval"] == 0:
                print(f"\nUpdate {update:04d} | Step {global_step:,} | Mean Return: {self.env.mean_return:.2f}")
                print(f"   D(expert): {disc_metrics['expert_D']:.3f} | D(policy): {disc_metrics['policy_D']:.3f}")
                print(f"   PPO Loss: {ppo_metrics['total_loss']:.3f} | Ent: {ppo_metrics['entropy']:.3f} | KL: {ppo_metrics['approx_kl']:.4f}")

            # ── 5. Save Checkpoints ────────────────────────────────────────
            if update % self.config["training"]["save_interval"] == 0:
                self.policy.save(os.path.join(self.checkpoint_dir, f"policy_step_{global_step}.pt"))
                self.discriminator.save(os.path.join(self.checkpoint_dir, f"disc_step_{global_step}.pt"))
                # CRITICAL: Save normalizer stats so video renderer uses the same normalization
                np.savez(os.path.join(self.checkpoint_dir, f"obs_rms_step_{global_step}.npz"),
                         mean=self.env.obs_rms.mean,
                         var=self.env.obs_rms.var,
                         count=np.array([self.env.obs_rms.count]))

        pbar.close()
        # Final save
        self.policy.save(os.path.join(self.checkpoint_dir, "policy_final.pt"))
        np.savez(os.path.join(self.checkpoint_dir, "obs_rms_final.npz"),
                 mean=self.env.obs_rms.mean,
                 var=self.env.obs_rms.var,
                 count=np.array([self.env.obs_rms.count]))
        print("\n🎉 Training Complete!")


if __name__ == "__main__":
    # Test creation and full initialization 
    # (Without running entire training so it doesn't take hours to test)
    print("=" * 55)
    print("  GAIL Trainer — Sanity Test")
    print("=" * 55)
    
    # We must first ensure we have dummy expert data
    from utils.expert_data import generate_dummy_expert_data
    generate_dummy_expert_data("data/expert_trajectories.npz", num_steps=5000)
    
    trainer = GAILTrainer()
    
    print("\n✅ Initialization successful.")
    
    # Run slightly to ensure there are no shape/forward pass crashes
    print("Testing 1 tiny rollout loop to verify tensor flow...")
    obs, _ = trainer.env.reset()
    trainer.rollout_steps = 20  # Set super small
    trainer.buffer.max_size = 20
    obs = trainer.collect_rollouts(obs)
    d_m = trainer.update_discriminator()
    p_m = trainer.ppo_trainer.update(trainer.buffer)
    
    print("\n✅ GAIL Training components mesh properly.")
    os.remove("data/expert_trajectories.npz")
