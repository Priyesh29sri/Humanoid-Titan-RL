"""
utils/expert_data.py
====================
Expert data loader for GAIL.

WHAT THIS DOES:
  Loads pre-recorded expert trajectories (from an actual expert policy or human),
  and provides a way to sample random batches of (state, action) pairs for the
  discriminator to train on.

DEBUGGING TIPS:
  - If discriminator loss is 0 immediately: make sure expert data is scaled exactly
    the same way as the policy data (normalization is crucial).
  - Included here is a `generate_dummy_expert_data()` function so you can test
    the entire pipeline without waiting 10 hours for a PPO agent to train.
"""

import numpy as np
import torch
import os

class ExpertDataset:
    def __init__(self, data_path: str, max_trajectories: int = None):
        """
        Args:
            data_path: Path to the .npz file containing expert data.
            max_trajectories: If set, limits how many trajectories we load.
        """
        assert os.path.exists(data_path), f"Expert data not found at {data_path}"
        
        print(f"[ExpertData] Loading from {data_path}...")
        data = np.load(data_path)
        
        self.obs = data['obs']          # Shape: (total_steps, 44)
        self.actions = data['actions']  # Shape: (total_steps, 17)
        
        # If the dataset was saved as multiple trajectories, we might truncate
        if 'episode_starts' in data and max_trajectories is not None:
            starts = np.where(data['episode_starts'] == 1)[0]
            if len(starts) > max_trajectories:
                cutoff_idx = starts[max_trajectories]
                self.obs = self.obs[:cutoff_idx]
                self.actions = self.actions[:cutoff_idx]
        
        self.size = len(self.obs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ExpertData] Loaded {self.size} transitions.")

    def sample(self, batch_size: int):
        """
        Grab a random batch of (state, action) pairs.
        
        Returns:
            obs_batch: torch Tensor (batch_size, 44)
            act_batch: torch Tensor (batch_size, 17)
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        
        obs_batch = torch.FloatTensor(self.obs[indices]).to(self.device)
        act_batch = torch.FloatTensor(self.actions[indices]).to(self.device)
        
        return obs_batch, act_batch

import glob

class PHUMADataset:
    """
    Proxy hack dataset loader to translate PHUMA G1 Data (29 DoF) into PyBullet Humanoid-v0 (17 DoF).
    DO NOT USE FOR REAL ROBOTICS. THIS IS A DEMONSTRATION PROXY!
    """
    def __init__(self, data_dir: str, max_files: int = 50):
        assert os.path.exists(data_dir), f"PHUMA data not found at {data_dir}"
        print(f"[PHUMAData] Scanning {data_dir} for .npy sequences...")
        
        files = glob.glob(os.path.join(data_dir, "**/*.npy"), recursive=True)
        if len(files) > max_files:
            files = files[:max_files]
            
        all_obs = []
        all_acts = []
        
        print(f"[PHUMAData] Processing {len(files)} trajectory files...")
        for fpath in files:
            data = np.load(fpath, allow_pickle=True).item()
            root_trans = data['root_trans'] # (N, 3)
            root_ori = data['root_ori']     # (N, 4)
            dof_pos = data['dof_pos']       # (N, 29)
            fps = float(data.get('fps', 30.0))
            
            N = len(root_trans)
            
            # --- 1. Synthesize Observation (44,) ---
            obs = np.zeros((N, 44), dtype=np.float32)
            
            # Z height (index 0)
            obs[:, 0] = root_trans[:, 2]
            
            # Quat orientation -> we skip precise mappings and just feed orientation proxies
            obs[:, 1:5] = root_ori  
            
            # Velocities via diff
            root_vel = np.zeros((N, 3), dtype=np.float32)
            root_vel[:-1] = (root_trans[1:] - root_trans[:-1]) * fps
            obs[:, 5:8] = root_vel
            
            # Sliced Joint Positions (first 17 joints out of 29)
            obs[:, 10:27] = dof_pos[:, :17]
            
            # Joint Velocities
            joint_vel = np.zeros((N, 29), dtype=np.float32)
            joint_vel[:-1] = (dof_pos[1:] - dof_pos[:-1]) * fps
            obs[:, 27:44] = joint_vel[:, :17]
            
            # --- 2. Synthesize Action (17,) ---
            # Approximating action as PD-control delta to next frame
            acts = np.zeros((N, 17), dtype=np.float32)
            acts[:-1] = (dof_pos[1:, :17] - dof_pos[:-1, :17]) * fps * 0.1 
            acts = np.clip(acts, -1.0, 1.0)
            
            all_obs.append(obs)
            all_acts.append(acts)
            
        self.obs = np.concatenate(all_obs, axis=0)
        self.actions = np.concatenate(all_acts, axis=0)
        
        self.size = len(self.obs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[PHUMAData] Successfully parsed {self.size} proxy transitions!")

    def sample(self, batch_size: int):
        indices = np.random.randint(0, self.size, size=batch_size)
        obs_batch = torch.FloatTensor(self.obs[indices]).to(self.device)
        act_batch = torch.FloatTensor(self.actions[indices]).to(self.device)
        return obs_batch, act_batch

# ════════════════════════════════════════════════════════════════════════════
# HELPER: Generate Dummy Data (For Testing Pipeline only)
# ════════════════════════════════════════════════════════════════════════════
def generate_dummy_expert_data(save_path: str, num_steps: int = 10000, obs_dim: int = 44, act_dim: int = 17):
    """
    Creates fake expert data just so we can test the GAIL training loop
    without needing a real pre-trained model.
    """
    print(f"[ExpertData] Generating DUMMY expert data ({num_steps} steps)...")
    
    # Generate random data that resembles normalized stats (mean 0, std 1)
    fake_obs = np.random.randn(num_steps, obs_dim).astype(np.float32)
    
    # Fake actions in [-1, 1]
    fake_actions = np.clip(np.random.randn(num_steps, act_dim) * 0.5, -1.0, 1.0).astype(np.float32)
    
    # Mark episodes every 1000 steps
    episode_starts = np.zeros(num_steps, dtype=np.int32)
    episode_starts[::1000] = 1
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez(save_path, obs=fake_obs, actions=fake_actions, episode_starts=episode_starts)
    
    print(f"[ExpertData] Saved dummy data to {save_path}")


if __name__ == "__main__":
    print("=" * 55)
    print("  ExpertDataset — Sanity Test")
    print("=" * 55)
    
    dummy_path = "data/dummy_expert.npz"
    generate_dummy_expert_data(dummy_path, num_steps=5000)
    
    dataset = ExpertDataset(dummy_path)
    obs_b, act_b = dataset.sample(batch_size=64)
    
    assert obs_b.shape == (64, 44)
    assert act_b.shape == (64, 17)
    
    print("✅ Expert data loader works perfectly.")
    
    # Clean up dummy test file
    os.remove(dummy_path)
