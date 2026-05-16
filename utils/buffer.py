"""
utils/buffer.py
===============
On-policy rollout buffer for PPO and GAIL.

WHAT THIS DOES:
  Temporarily stores data collected while the agent interacts with the environment.
  Once the buffer is full, it calculates advantages (GAE) and returns the data
  in shuffled mini-batches for PyTorch to train on.

WHY ON-POLICY?
  PPO is an "on-policy" algorithm. This means it can ONLY learn from data
  collected by its CURRENT policy. After one training update, the policy changes,
  so the old data must be thrown away (buffer.clear()).

DEBUGGING TIPS:
  - If agent doesn't learn long-term tasks: check if gamma is too low.
  - If loss is unstable: ensure advantages are normalized (we do this in policy.py).
"""

import numpy as np
import torch

class RolloutBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int, gamma: float = 0.99, lam: float = 0.95):
        """
        Args:
            obs_dim: Dimension of observation space (44)
            act_dim: Dimension of action space (17)
            size: Number of steps to collect before updating (e.g., 2048)
            gamma: Discount factor for future rewards
            lam: GAE lambda for bias-variance tradeoff
        """
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.max_size = size
        self.gamma = gamma
        self.lam = lam
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Pre-allocate numpy arrays for speed ──────────────────────────────
        self.obs       = np.zeros((size, obs_dim), dtype=np.float32)
        self.actions   = np.zeros((size, act_dim), dtype=np.float32)
        self.rewards   = np.zeros(size, dtype=np.float32)
        self.values    = np.zeros(size, dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.dones     = np.zeros(size, dtype=np.float32)  # 1.0 if episode ended, 0.0 otherwise
        
        # Will be calculated at the end of rollout
        self.advantages = np.zeros(size, dtype=np.float32)
        self.returns    = np.zeros(size, dtype=np.float32)
        
        self.ptr = 0  # Current index in the buffer

    def store(self, obs, action, reward, value, log_prob, done):
        """Save a single timestep of experience into the buffer."""
        assert self.ptr < self.max_size, "RolloutBuffer is full! Call compute_gae() and get_batches()."
        
        self.obs[self.ptr]       = obs
        self.actions[self.ptr]   = action
        self.rewards[self.ptr]   = reward
        self.values[self.ptr]    = value
        self.log_probs[self.ptr] = log_prob
        self.dones[self.ptr]     = float(done)
        
        self.ptr += 1

    def compute_gae(self, last_value: float, last_done: float):
        """
        Calculate Generalized Advantage Estimation (GAE).
        
        Args:
            last_value: The critic's value estimate for the state AFTER the final step.
            last_done: Whether the final step ended the episode.
        """
        # We work backwards from the last step to the first step
        last_gae_lam = 0
        for step in reversed(range(self.max_size)):
            # If we are at the very last step in the buffer, use the provided 'last_value'
            if step == self.max_size - 1:
                next_non_terminal = 1.0 - last_done
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[step]
                next_value = self.values[step + 1]
                
            # TD Error: reward + gamma * V(s') - V(s)
            delta = self.rewards[step] + self.gamma * next_value * next_non_terminal - self.values[step]
            
            # GAE: delta + gamma * lambda * GAE(s')
            last_gae_lam = delta + self.gamma * self.lam * next_non_terminal * last_gae_lam
            
            self.advantages[step] = last_gae_lam
            
        # Target returns for the critic are just Advantages + Values
        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        """
        Generator that returns shuffled mini-batches of data as PyTorch tensors.
        Called during the PPO update loop.
        """
        assert self.ptr == self.max_size, "Buffer not full yet!"
        
        indices = np.random.permutation(self.max_size)
        
        for start_idx in range(0, self.max_size, batch_size):
            batch_idx = indices[start_idx : start_idx + batch_size]
            
            yield (
                torch.FloatTensor(self.obs[batch_idx]).to(self.device),
                torch.FloatTensor(self.actions[batch_idx]).to(self.device),
                torch.FloatTensor(self.log_probs[batch_idx]).to(self.device),
                torch.FloatTensor(self.advantages[batch_idx]).to(self.device),
                torch.FloatTensor(self.returns[batch_idx]).to(self.device)
            )

    def clear(self):
        """Reset the buffer pointer to start collecting fresh data."""
        self.ptr = 0


# ════════════════════════════════════════════════════════════════════════════
# QUICK SANITY TEST
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("  RolloutBuffer — Sanity Test")
    print("=" * 55)
    
    buf = RolloutBuffer(obs_dim=44, act_dim=17, size=100)
    for i in range(100):
        # Fake data
        buf.store(np.random.randn(44), np.random.randn(17), 1.0, 0.5, -1.0, done=(i % 10 == 0))
        
    buf.compute_gae(last_value=0.0, last_done=False)
    
    batches = list(buf.get_batches(batch_size=32))
    print(f"Generated {len(batches)} batches.")
    assert len(batches) == 4  # 100 // 32 + 1 = 4 batches (32, 32, 32, 4)
    print("✅ Buffer works perfectly.")
