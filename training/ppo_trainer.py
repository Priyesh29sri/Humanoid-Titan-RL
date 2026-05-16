"""
training/ppo_trainer.py
=======================
Handles the actual PPO neural network updates.

DEBUGGING TIPS:
  - If approximate KL divergence explodes (e.g. > 0.05), the learning rate is likely
    too high, causing the policy to change too drastically in one step.
  - If the agent stops exploring and gets stuck, check the entropy coefficient.
"""

import torch
import torch.nn as nn
from utils.buffer import RolloutBuffer
from models.policy import ActorCritic

class PPOTrainer:
    def __init__(self, policy: ActorCritic, config: dict):
        self.policy = policy
        self.config = config["ppo"]
        
        self.epochs = self.config["epochs"]
        self.batch_size = self.config["batch_size"]
        self.max_grad_norm = self.config["max_grad_norm"]
        
        # KL early stopping: if policy changes too much in one update, stop
        # This prevents the entropy explosion we saw at step ~700k
        self.target_kl = self.config.get("target_kl", 0.015)
        
        # PPO usually has separate learning rates for Actor and Critic
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': self.config["lr_actor"]},
            {'params': self.policy.critic.parameters(), 'lr': self.config["lr_critic"]},
            {'params': [self.policy.log_std], 'lr': self.config["lr_actor"]}
        ])

    def update(self, buffer: RolloutBuffer):
        """
        Runs the PPO optimization loop.
        
        Args:
            buffer: A full RolloutBuffer containing collected transitions.
            
        Returns:
            A dictionary containing the average losses and metrics over the update.
        """
        # Metrics trackers for logging
        metrics = {
            "actor_loss": 0, "value_loss": 0, "entropy": 0, 
            "approx_kl": 0, "clip_frac": 0, "total_loss": 0
        }
        num_updates = 0
        
        # ── Optimize over multiple epochs ────────────────────────────────────
        for epoch in range(self.epochs):
            # Iterate over shuffled mini-batches
            generator = buffer.get_batches(self.batch_size)
            epoch_kl = 0
            epoch_batches = 0
            
            for obs, actions, old_log_probs, advantages, returns in generator:
                
                # ── Calculate Loss ───────────────────────────────────────────
                loss, info = self.policy.compute_ppo_loss(
                    obs, actions, old_log_probs, advantages, returns
                )
                
                # ── Gradient Step ────────────────────────────────────────────
                self.optimizer.zero_grad()
                loss.backward()
                
                # Clip gradients to prevent exploding gradients
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                
                self.optimizer.step()
                
                # ── Accumulate metrics ───────────────────────────────────────
                for k in metrics.keys():
                    metrics[k] += info[k]
                num_updates += 1
                epoch_kl += info["approx_kl"]
                epoch_batches += 1
                
            # ── KL Early Stopping ────────────────────────────────────────────
            # If the policy has diverged too much from collected data, stop
            # updating early. This prevents the entropy explosion we saw before.
            avg_kl = epoch_kl / max(epoch_batches, 1)
            if avg_kl > self.target_kl:
                break  # Stop training — policy is already too far from old policy
                
        # ── Average out metrics ──────────────────────────────────────────────
        for k in metrics.keys():
            metrics[k] /= max(num_updates, 1)
            
        return metrics
