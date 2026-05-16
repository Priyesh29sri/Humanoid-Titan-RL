"""
env/humanoid_env.py
===================
A clean wrapper around HumanoidBulletEnv-v0.

WHY DO WE NEED A WRAPPER?
  The raw gymnasium environment works, but for GAIL training we need:
  1. Observation normalization  → neural nets train better on [-1, 1] scaled inputs
  2. Episode statistics logging → so we can plot rewards over time
  3. A 'gail_reward' injection  → GAIL replaces env reward with discriminator output
  4. Seed control               → reproducible experiments

WHAT THIS FILE DOES:
  - Wraps HumanoidBulletEnv-v0 via gymnasium's Wrapper API
  - Tracks episode return, length, and step count
  - Supports running mean/std normalization of observations
  - Accepts an external GAIL reward signal during training

DEBUGGING TIPS:
  - If env won't render: make sure render_mode="human" is only used in 1 env
  - If obs values are huge: normalization is OFF — turn it on
  - If episode never ends: max_episode_steps may be too high in config.yaml
"""

import gymnasium as gym              # Standard RL environment interface
import pybullet_envs_gymnasium       # Registers HumanoidBulletEnv-v0 with gym # noqa: F401
import numpy as np                   # For array math (mean, std, clip)
from collections import deque        # Efficient fixed-size buffer for episode stats
import yaml                          # To load config.yaml values
import os                            # For path handling


# ════════════════════════════════════════════════════════════════════════════
# CLASS: RunningMeanStd
# ════════════════════════════════════════════════════════════════════════════
class RunningMeanStd:
    """
    WHAT IT IS (simple):
        Tracks the average and spread of numbers seen so far — updates
        live as new data comes in, without storing all past data.

    WHAT IT IS (technical):
        Online (Welford's) algorithm for computing running mean and variance.
        Used to normalize observations to zero mean, unit variance.

    WHY WE USE IT:
        Neural networks converge much faster when inputs are roughly in [-1, 1].
        If raw obs values range from -100 to +100, gradients become unstable.

    WHERE IT IS USED:
        Called once per step in HumanoidEnv.normalize_obs() during training.
    """

    def __init__(self, shape):
        # shape: the shape of one observation, e.g. (44,)
        self.mean  = np.zeros(shape, dtype=np.float64)   # Running mean
        self.var   = np.ones(shape,  dtype=np.float64)   # Running variance
        self.count = 1e-4                                 # Small init avoids div-by-zero

    def update(self, x: np.ndarray):
        """
        Update running statistics with a new batch or single observation.
        Uses Welford's online algorithm.

        Args:
            x: numpy array of shape matching self.mean
        """
        # Ensure x is at least 2D: shape (batch, obs_dim) or (1, obs_dim)
        x = np.atleast_2d(x)

        batch_count = x.shape[0]                     # Number of new samples
        batch_mean  = x.mean(axis=0)                 # Mean of new batch
        batch_var   = x.var(axis=0)                  # Variance of new batch

        total_count = self.count + batch_count

        # Parallel computation of combined mean (weighted average)
        delta       = batch_mean - self.mean
        new_mean    = self.mean + delta * (batch_count / total_count)

        # Combined variance via parallel variance formula
        m_a         = self.var * self.count
        m_b         = batch_var * batch_count
        m2          = m_a + m_b + (delta ** 2) * (self.count * batch_count / total_count)
        new_var     = m2 / total_count

        # Update stored values
        self.mean   = new_mean
        self.var    = new_var
        self.count  = total_count

    def normalize(self, x: np.ndarray, clip_range: float = 5.0) -> np.ndarray:
        """
        Normalize x using current mean and std.
        Clips to [-clip_range, +clip_range] to avoid extreme values.

        Args:
            x:          observation array
            clip_range: max absolute value after normalization (default 5.0)

        Returns:
            Normalized numpy array, same shape as x
        """
        std = np.sqrt(self.var + 1e-8)          # +1e-8 prevents division by zero
        normalized = (x - self.mean) / std       # Zero mean, unit variance
        return np.clip(normalized, -clip_range, clip_range)  # Bounded output


# ════════════════════════════════════════════════════════════════════════════
# CLASS: HumanoidEnv
# ════════════════════════════════════════════════════════════════════════════
class HumanoidEnv(gym.Wrapper):
    """
    WHAT IT IS (simple):
        Our custom wrapper around the PyBullet humanoid robot environment.
        Think of it as a "smart remote control" for the robot that also
        keeps track of performance and can swap out the reward signal.

    WHAT IT IS (technical):
        gym.Wrapper subclass that intercepts step() and reset() calls to:
          - Normalize observations online
          - Track episodic return and length
          - Inject external GAIL reward during training
          - Log stats for plotting

    WHY WE USE IT:
        GAIL replaces environment reward with the discriminator's output.
        We need a clean place to inject that without modifying stable_baselines
        or the raw gym env.

    WHERE IT IS USED:
        Instantiated in main.py and training/gail_trainer.py
    """

    def __init__(self, config: dict, render: bool = False, seed: int = 42):
        """
        Args:
            config:  Full config dict loaded from config.yaml
            render:  If True, opens PyBullet GUI window (do NOT use during training)
            seed:    Random seed for reproducibility
        """
        # ── 1. Read environment config section ──────────────────────────────
        env_cfg = config["env"]

        # ── 2. Build the raw gym environment ────────────────────────────────
        # render_mode="human"  → opens a 3D window (slow, use only for demos)
        # render_mode=None     → headless (fast, use during training)
        render_mode = "human" if render else None

        raw_env = gym.make(
            env_cfg["name"],                     # "HumanoidBulletEnv-v0"
            render_mode=render_mode,
        )

        # ── 3. Apply episode step limit ──────────────────────────────────────
        # TimeLimit wrapper cuts off episodes that run too long
        raw_env = gym.wrappers.TimeLimit(
            raw_env,
            max_episode_steps=env_cfg["max_episode_steps"]  # e.g. 1000
        )

        # ── 4. Call parent Wrapper __init__ ─────────────────────────────────
        super().__init__(raw_env)

        # ── 5. Store dimensions (we'll reference these everywhere) ───────────
        self.obs_dim = self.observation_space.shape[0]   # 44
        self.act_dim = self.action_space.shape[0]         # 17

        # ── 6. Observation normalizer ───────────────────────────────────────
        self.obs_rms          = RunningMeanStd(shape=(self.obs_dim,))
        self.normalize_obs_flag = True   # Toggle via env.normalize_obs_flag = False

        # ── 7. Episode tracking ─────────────────────────────────────────────
        self._episode_return  = 0.0     # Accumulates reward for current episode
        self._episode_length  = 0       # Step counter for current episode
        self._total_steps     = 0       # Global step counter across all episodes

        # Rolling window of last 100 episode returns (for logging)
        self._return_history  = deque(maxlen=100)

        # ── 8. GAIL reward state ────────────────────────────────────────────
        # During GAIL training, external code sets this each step
        self._gail_reward     = None    # float or None
        self._use_gail_reward = False   # Set True during GAIL training

        # ── 9. Seed the environment ─────────────────────────────────────────
        self.seed_val = seed

        # ── 10. Info dict (returned by step, useful for debugging) ──────────
        self._last_info = {}

    # ────────────────────────────────────────────────────────────────────────
    # RESET
    # ────────────────────────────────────────────────────────────────────────
    def reset(self, **kwargs):
        """
        Reset the robot to its start position at the beginning of an episode.

        Returns:
            obs:  normalized observation array of shape (44,)
            info: dict with episode metadata
        """
        # Use seed only on first reset for reproducibility; after that, use None
        # so each episode starts with a slightly different initial state.
        # This is CRITICAL for training — otherwise the policy memorizes one
        # fixed starting position instead of generalizing to walk from any pose.
        seed_to_use = self.seed_val if self._total_steps == 0 else None
        obs, info = self.env.reset(seed=seed_to_use, **kwargs)

        # Convert to float32 (PyBullet returns float64 sometimes)
        obs = np.array(obs, dtype=np.float32)

        # Update running stats with first obs (helps normalizer warm up)
        self.obs_rms.update(obs)

        # Normalize
        if self.normalize_obs_flag:
            obs = self.obs_rms.normalize(obs).astype(np.float32)

        # Reset episode accumulators
        self._episode_return = 0.0
        self._episode_length = 0

        self._last_info = info
        return obs, info

    # ────────────────────────────────────────────────────────────────────────
    # STEP
    # ────────────────────────────────────────────────────────────────────────
    def step(self, action: np.ndarray):
        """
        Apply an action and advance the simulation by one timestep.

        WHAT HAPPENS INSIDE:
          1. Forward action to PyBullet (moves robot joints)
          2. Get raw env reward (forward velocity bonus, etc.)
          3. If GAIL mode: REPLACE reward with discriminator output
          4. Normalize observation
          5. Update episode stats

        Args:
            action: numpy array of shape (17,), values in [-1, 1]

        Returns:
            obs:        normalized observation (44,)
            reward:     scalar — env reward OR GAIL reward
            terminated: True if robot fell / task done
            truncated:  True if episode hit max_episode_steps
            info:       dict with 'episode' stats when episode ends
        """
        # ── 1. Clip action to valid range (safety) ───────────────────────────
        # Policy may output slightly outside [-1, 1] due to floating point
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        # ── 2. Step the real environment ─────────────────────────────────────
        obs, env_reward, terminated, truncated, info = self.env.step(action)
        obs = np.array(obs, dtype=np.float32)

        # ── 3. Normalize observation (update running stats) ──────────────────
        self.obs_rms.update(obs)
        if self.normalize_obs_flag:
            obs = self.obs_rms.normalize(obs).astype(np.float32)

        # ── 4. Choose reward source ───────────────────────────────────────────
        # During GAIL training: use discriminator reward (set externally)
        # During pre-training or eval: use native env reward
        if self._use_gail_reward and self._gail_reward is not None:
            reward = float(self._gail_reward)
        else:
            reward = float(env_reward)

        # ── 5. Update episode statistics ─────────────────────────────────────
        self._episode_return += reward
        self._episode_length += 1
        self._total_steps    += 1

        # ── 6. If episode ended, record stats and add to info dict ───────────
        done = terminated or truncated
        if done:
            self._return_history.append(self._episode_return)

            # Add episode summary to info — used by the training loop for logging
            info["episode"] = {
                "return":        round(self._episode_return, 3),
                "length":        self._episode_length,
                "mean_return":   round(np.mean(self._return_history), 3),
                "total_steps":   self._total_steps,
            }

        self._last_info = info
        return obs, reward, terminated, truncated, info

    # ────────────────────────────────────────────────────────────────────────
    # GAIL REWARD INJECTION
    # ────────────────────────────────────────────────────────────────────────
    def set_gail_reward(self, reward: float):
        """
        Called by the GAIL training loop each step to inject discriminator reward.

        SIMPLE EXPLANATION:
            The GAIL discriminator watches the robot and says "is this
            how an expert would move?" — that score becomes the reward.

        Args:
            reward: float from discriminator output (log probability of being expert)
        """
        self._gail_reward     = reward
        self._use_gail_reward = True

    def disable_gail_reward(self):
        """Switch back to using native environment reward (for evaluation)."""
        self._use_gail_reward = False
        self._gail_reward     = None

    # ────────────────────────────────────────────────────────────────────────
    # PROPERTIES (read-only access to internal state)
    # ────────────────────────────────────────────────────────────────────────
    @property
    def mean_return(self) -> float:
        """Average episode return over last 100 episodes."""
        return float(np.mean(self._return_history)) if self._return_history else 0.0

    @property
    def total_steps(self) -> int:
        """Total environment steps taken across all episodes."""
        return self._total_steps

    def __repr__(self):
        return (
            f"HumanoidEnv("
            f"obs_dim={self.obs_dim}, "
            f"act_dim={self.act_dim}, "
            f"steps={self._total_steps}, "
            f"mean_return={self.mean_return:.2f})"
        )


# ════════════════════════════════════════════════════════════════════════════
# FACTORY FUNCTION
# ════════════════════════════════════════════════════════════════════════════
def make_env(config_path: str = "config.yaml", render: bool = False) -> HumanoidEnv:
    """
    WHAT IT IS (simple):
        One-line way to create a ready-to-use HumanoidEnv.

    WHAT IT IS (technical):
        Factory function that loads config.yaml and wires up HumanoidEnv.
        All other modules use this instead of importing HumanoidEnv directly.

    WHY WE USE IT:
        Keeps all env creation logic in one place. If we change the env
        (e.g. add wrappers or change config path), we change it HERE only.

    WHERE IT IS USED:
        - main.py: to create training and eval envs
        - training/gail_trainer.py: to create rollout collection env

    Args:
        config_path: path to config.yaml (default: "config.yaml")
        render:      whether to open 3D GUI

    Returns:
        Fully configured HumanoidEnv instance
    """
    # Resolve path relative to this file's directory for safety
    base_dir    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = os.path.join(base_dir, config_path)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    env = HumanoidEnv(config=config, render=render, seed=config["env"]["seed"])
    return env


# ════════════════════════════════════════════════════════════════════════════
# QUICK SANITY TEST (run this file directly to verify)
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    """
    Run this with:
        venv/bin/python env/humanoid_env.py

    What it tests:
        1. Environment creates without error
        2. reset() returns correct shape
        3. step() with random action works
        4. GAIL reward injection works
        5. Episode stats are logged
    """
    print("=" * 55)
    print("  HumanoidEnv — Quick Sanity Test")
    print("=" * 55)

    # ── Create env ──────────────────────────────────────────
    env = make_env(render=False)
    print(f"\nEnv created: {env}")

    # ── Test reset ──────────────────────────────────────────
    obs, info = env.reset()
    print(f"\n[reset] obs shape : {obs.shape}")
    print(f"[reset] obs range : [{obs.min():.3f}, {obs.max():.3f}]")
    assert obs.shape == (44,), f"Expected (44,) got {obs.shape}"
    print("        ✅ reset() OK")

    # ── Test step with random action ─────────────────────────
    total_reward   = 0.0
    for step_i in range(50):
        action = env.action_space.sample()   # random joint torques
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            obs, _ = env.reset()
            break

    print(f"\n[step]  Ran 50 steps, total reward: {total_reward:.4f}")
    print(f"[step]  Final obs range: [{obs.min():.3f}, {obs.max():.3f}]")
    print("        ✅ step() OK")

    # ── Test GAIL reward injection ────────────────────────────
    env.reset()
    env.set_gail_reward(0.9)                  # Pretend discriminator says "expert-like"
    _, reward, _, _, _ = env.step(env.action_space.sample())
    assert reward == 0.9, f"GAIL reward not injected: got {reward}"
    print(f"\n[gail]  GAIL reward injected: {reward}")
    print("        ✅ GAIL reward injection OK")

    env.disable_gail_reward()
    _, reward, _, _, _ = env.step(env.action_space.sample())
    print(f"[gail]  After disable, native reward: {reward:.4f}")
    print("        ✅ disable_gail_reward() OK")

    env.close()
    print("\n" + "=" * 55)
    print("  🎉 ALL SANITY TESTS PASSED")
    print("=" * 55)
