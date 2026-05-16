"""
models/policy.py
================
PPO Actor-Critic Policy Network for GAIL Humanoid Locomotion.

ARCHITECTURE OVERVIEW:
  ┌─────────────────────────────────────────────────────────────┐
  │  Observation (44,)                                          │
  │       │                                                     │
  │  ┌────▼─────────────────────────────────┐                  │
  │  │  Shared Backbone                     │                  │
  │  │  Linear(44→256) → Tanh              │                  │
  │  │  Linear(256→256) → Tanh             │                  │
  │  └────┬──────────────────────┬──────────┘                  │
  │       │                      │                             │
  │  ┌────▼──────┐         ┌────▼──────┐                      │
  │  │  Actor    │         │  Critic   │                       │
  │  │ Head(256→17)│       │ Head(256→1)│                      │
  │  │  → μ      │         │  → V(s)   │                       │
  │  └───────────┘         └───────────┘                       │
  │  + log_std (learned,                                        │
  │     shape (17,), init=0)                                   │
  └─────────────────────────────────────────────────────────────┘

WHAT EACH OUTPUT MEANS:
  μ     (17,)  → mean of Gaussian action distribution per joint
  σ     (17,)  → std dev (= exp(log_std)) → exploration amount
  V(s)  (1,)   → estimated value of being in state s (critic)
  log π (1,)   → log probability of action a under current policy
  entropy(1,)  → randomness of policy (high = more exploration)

DEBUGGING TIPS:
  - If Actor loss explodes: check advantage normalization is ON
  - If Critic loss is huge: scale reward or use reward clipping
  - If policy collapses (std→0): increase entropy_coef in config
  - If NaN appears: lower learning rate or add gradient clipping
"""

import torch                          # PyTorch tensor operations
import torch.nn as nn                 # Neural network building blocks
import torch.nn.functional as F       # Functional ops (not needed here but standard import)
from torch.distributions import Normal  # Multivariate Gaussian for continuous actions
import numpy as np                    # For numpy↔tensor conversion utilities
import os                             # For checkpoint saving paths


# ════════════════════════════════════════════════════════════════════════════
# UTILITY: Weight Initialization
# ════════════════════════════════════════════════════════════════════════════
def orthogonal_init(module: nn.Module, gain: float = 1.0):
    """
    WHAT IT IS (simple):
        Sets the starting weights of a layer in a special way so that
        the network doesn't output garbage or explode at the start.

    WHAT IT IS (technical):
        Orthogonal initialization sets weight matrices to have orthonormal
        rows/columns. Combined with appropriate gain values, this keeps
        gradient magnitudes stable at the start of training.

    WHY WE USE IT:
        Default random init can cause early training instability.
        PPO papers (Mnih et al., Schulman et al.) consistently use
        orthogonal init with:
          gain=√2  for hidden layers (preserves activation variance)
          gain=0.01 for actor output  (starts near-zero → uniform policy)
          gain=1.0  for critic output (unbiased value estimates)

    WHERE IT IS USED:
        Called on every Linear layer in ActorCritic.__init__()
    """
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)   # Biases start at zero
    return module


# ════════════════════════════════════════════════════════════════════════════
# HELPER: Build a MLP (Multi-Layer Perceptron)
# ════════════════════════════════════════════════════════════════════════════
def build_mlp(input_dim: int,
              hidden_sizes: list,
              output_dim: int,
              activation: nn.Module = nn.Tanh,
              output_gain: float = 1.0) -> nn.Sequential:
    """
    WHAT IT IS (simple):
        Builds a stack of fully connected layers (a standard feedforward net).

    WHAT IT IS (technical):
        Creates: Linear → Act → Linear → Act → ... → Linear
        Each Linear layer uses orthogonal init.
        The final layer uses output_gain (different from hidden layers).

    Args:
        input_dim:    number of input features
        hidden_sizes: list of hidden layer sizes, e.g. [256, 256]
        output_dim:   number of output features
        activation:   activation function class (not instance)
        output_gain:  orthogonal init gain for the LAST layer

    Returns:
        nn.Sequential containing all layers

    Example:
        build_mlp(44, [256, 256], 17, nn.Tanh, output_gain=0.01)
        → Linear(44→256) → Tanh → Linear(256→256) → Tanh → Linear(256→17)
    """
    layers = []
    prev_dim = input_dim

    # ── Hidden layers ────────────────────────────────────────────────────────
    for i, hidden_dim in enumerate(hidden_sizes):
        linear = orthogonal_init(nn.Linear(prev_dim, hidden_dim), gain=np.sqrt(2))
        layers.append(linear)
        layers.append(activation())    # Tanh activation after each linear layer
        prev_dim = hidden_dim

    # ── Output layer (no activation!) ────────────────────────────────────────
    # Why no activation? The actor outputs raw means (unbounded is fine for Gaussian)
    # The critic outputs state values (can be any real number)
    output_layer = orthogonal_init(nn.Linear(prev_dim, output_dim), gain=output_gain)
    layers.append(output_layer)

    return nn.Sequential(*layers)


# ════════════════════════════════════════════════════════════════════════════
# MAIN CLASS: ActorCritic
# ════════════════════════════════════════════════════════════════════════════
class ActorCritic(nn.Module):
    """
    WHAT IT IS (simple):
        The robot's combined brain: one part decides actions (Actor),
        another part evaluates situations (Critic). They share the
        first two layers to avoid learning the same features twice.

    WHAT IT IS (technical):
        Implements a shared-trunk Actor-Critic with:
          - Separate heads for policy (actor) and value function (critic)
          - Diagonal Gaussian policy (independent per-joint noise)
          - Learnable log_std parameter (shape = action_dim)
          - get_action()    → for rollout data collection
          - evaluate()      → for PPO loss computation
          - get_value()     → for bootstrapping in GAE

    WHERE IT IS USED:
        - training/ppo_trainer.py: to compute PPO loss and update weights
        - training/gail_trainer.py: to collect rollout trajectories
        - main.py: to create and save/load the policy
    """

    def __init__(self, obs_dim: int, act_dim: int, config: dict):
        """
        Args:
            obs_dim: observation space dimension (44 for humanoid)
            act_dim: action space dimension (17 for humanoid)
            config:  full config dict (uses config['network'] and config['ppo'])
        """
        super().__init__()

        # ── Read architecture config ─────────────────────────────────────────
        net_cfg    = config["network"]
        hidden     = net_cfg["actor_hidden"]   # e.g. [256, 256]

        # Map "tanh"/"relu" string from config to actual nn.Module class
        act_fn_map = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}
        act_fn     = act_fn_map[net_cfg["activation"].lower()]

        self.obs_dim = obs_dim
        self.act_dim = act_dim

        # ── Actor network ─────────────────────────────────────────────────────
        # output_gain=0.01: initial output near zero → near-uniform policy
        # This is important! If actor starts with large outputs, it immediately
        # "commits" to actions before it has learned anything useful.
        self.actor = build_mlp(
            input_dim    = obs_dim,
            hidden_sizes = hidden,
            output_dim   = act_dim,
            activation   = act_fn,
            output_gain  = 0.01       # <<< Critical: small gain for random initial policy
        )

        # ── Critic network ────────────────────────────────────────────────────
        # output_gain=1.0: unbiased value estimates from the start
        self.critic = build_mlp(
            input_dim    = obs_dim,
            hidden_sizes = hidden,
            output_dim   = 1,         # Single scalar: V(s)
            activation   = act_fn,
            output_gain  = 1.0
        )

        # ── Log standard deviation (learnable parameter) ──────────────────────
        # WHY log_std and not std directly?
        #   std must be positive. log_std can be any real number → easier to optimize.
        #   std = exp(log_std) is always positive.
        #
        # WHY initialize to 0?
        #   exp(0) = 1.0 → initial std = 1.0 → moderate exploration
        #
        # Shape: (act_dim,) — each joint has its own independent noise level
        self.log_std = nn.Parameter(torch.zeros(act_dim))

        # ── Store config ─────────────────────────────────────────────────────
        self.entropy_coef  = config["ppo"]["entropy_coef"]
        self.clip_eps      = config["ppo"]["clip_eps"]
        self.value_coef    = config["ppo"]["value_loss_coef"]

        # ── Device (CPU or GPU) ───────────────────────────────────────────────
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

        print(f"[ActorCritic] Created on device: {self.device}")
        print(f"[ActorCritic] obs_dim={obs_dim}, act_dim={act_dim}")
        print(f"[ActorCritic] Actor params:  {sum(p.numel() for p in self.actor.parameters()):,}")
        print(f"[ActorCritic] Critic params: {sum(p.numel() for p in self.critic.parameters()):,}")
        print(f"[ActorCritic] Total params:  {sum(p.numel() for p in self.parameters()):,}")

    # ────────────────────────────────────────────────────────────────────────
    # FORWARD PASS: Get action distribution
    # ────────────────────────────────────────────────────────────────────────
    def _get_distribution(self, obs: torch.Tensor) -> Normal:
        """
        Given an observation, return the Gaussian action distribution.

        SIMPLE:
            "Here's what the robot sees → here's what distribution of
            actions it would pick from"

        TECHNICAL:
            Returns Normal(μ=actor(obs), σ=exp(log_std))
            This is a diagonal Gaussian — each of the 17 joints is
            independent (no covariance between joints).

        Args:
            obs: tensor of shape (batch, 44) or (44,)

        Returns:
            Normal distribution object (batch_shape = batch, event_shape = 17)
        """
        mu  = self.actor(obs)                    # Shape: (batch, 17) — action means
        std = self.log_std.exp().expand_as(mu)   # Shape: (batch, 17) — std per joint
        return Normal(mu, std)

    # ────────────────────────────────────────────────────────────────────────
    # GET ACTION: Used during rollout collection
    # ────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def get_action(self, obs: np.ndarray):
        """
        Sample an action from the policy. Used during environment interaction.

        SIMPLE:
            "Look at the environment, decide what to do, also tell me
            how confident you were about that decision."

        TECHNICAL:
            1. Convert obs to tensor
            2. Get Gaussian distribution N(μ, σ²)
            3. Sample action (for training) or use mean (for evaluation)
            4. Return action, log_prob, value as numpy arrays

        Args:
            obs: numpy array (44,) — current observation from env

        Returns:
            action:   numpy (17,) — joint torques to apply
            log_prob: numpy scalar — log π(action | obs), needed for PPO ratio
            value:    numpy scalar — critic's estimate of V(obs)

        DEBUGGING TIP:
            If actions are always near 0: log_std is too negative → add entropy bonus
            If actions are always ±1:    log_std is too positive → reduce entropy_coef
        """
        # Ensure obs is a tensor on the right device
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)  # (1, 44)

        # Get action distribution
        dist   = self._get_distribution(obs_t)

        # Sample action from Gaussian (stochastic during training)
        action = dist.sample()                   # Shape: (1, 17)

        # Log probability of this action under current policy
        # .sum(-1): sum log_probs across action dimensions (diagonal Gaussian)
        log_prob = dist.log_prob(action).sum(-1)  # Shape: (1,)

        # Critic value estimate
        value = self.critic(obs_t)               # Shape: (1, 1)

        # Return as numpy scalars / arrays (no gradient needed)
        return (
            action.squeeze(0).cpu().numpy(),     # (17,) numpy
            log_prob.squeeze(0).cpu().item(),    # scalar float
            value.squeeze().cpu().item()         # scalar float
        )

    @torch.no_grad()
    def get_action_mean(self, obs: np.ndarray) -> np.ndarray:
        """
        Get deterministic action (mean of distribution). Used for evaluation only.
        Deterministic → no randomness → evaluates true policy performance.
        """
        obs_t  = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        mu     = self.actor(obs_t)
        return mu.squeeze(0).cpu().numpy()

    # ────────────────────────────────────────────────────────────────────────
    # EVALUATE: Used during PPO update
    # ────────────────────────────────────────────────────────────────────────
    def evaluate(self, obs: torch.Tensor, actions: torch.Tensor):
        """
        Re-evaluate stored observations and actions under the CURRENT policy.
        This is the core of PPO's on-policy update.

        SIMPLE:
            "We tried these actions before. Now that the policy has changed
            a bit, how likely would the NEW policy be to take those same actions?"

        TECHNICAL:
            Returns:
              - log_probs:  log π_new(a|s)  — used in PPO ratio
              - values:     V_new(s)         — used in value function loss
              - entropy:    H[π_new(·|s)]    — used in entropy bonus

        Args:
            obs:     tensor (batch, 44)
            actions: tensor (batch, 17) — actions that were taken previously

        Returns:
            log_probs: tensor (batch,)
            values:    tensor (batch,)
            entropy:   tensor (batch,)
        """
        dist      = self._get_distribution(obs)

        # Log prob of the OLD actions under NEW policy
        log_probs = dist.log_prob(actions).sum(-1)   # (batch,)

        # State values from critic
        values    = self.critic(obs).squeeze(-1)      # (batch,)

        # Entropy of the distribution — higher = more random = more exploration
        # We add entropy to the PPO loss to discourage premature convergence
        entropy   = dist.entropy().sum(-1)            # (batch,)

        return log_probs, values, entropy

    # ────────────────────────────────────────────────────────────────────────
    # GET VALUE: Used for GAE computation
    # ────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def get_value(self, obs: np.ndarray) -> float:
        """
        Get critic's value estimate for a single observation.
        Used in GAE to bootstrap the value of the last state in a rollout.

        Args:
            obs: numpy (44,)

        Returns:
            scalar float — V(obs)
        """
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        return self.critic(obs_t).squeeze().cpu().item()

    # ────────────────────────────────────────────────────────────────────────
    # PPO LOSS COMPUTATION
    # ────────────────────────────────────────────────────────────────────────
    def compute_ppo_loss(self,
                         obs:          torch.Tensor,
                         actions:      torch.Tensor,
                         old_log_probs: torch.Tensor,
                         advantages:   torch.Tensor,
                         returns:      torch.Tensor):
        """
        Compute the full PPO loss = actor_loss + value_loss + entropy_bonus.

        STEP-BY-STEP EXPLANATION:

        Step 1 — Probability Ratio r(θ):
            r = π_new(a|s) / π_old(a|s)
              = exp(log π_new - log π_old)
            "How much more or less likely is the new policy to take this action?"
            r > 1: new policy takes action more often
            r < 1: new policy takes action less often

        Step 2 — Clipped Surrogate Objective (PPO trick):
            L = min( r · A,  clip(r, 1-ε, 1+ε) · A )
            "Update the policy towards the advantage, BUT don't change
            r too far from 1 (trust region enforcement)."
            ε = 0.2 means r stays in [0.8, 1.2]

        Step 3 — Value Loss:
            L_v = MSE( V(s), returns )
            "Train the critic to predict actual returns."

        Step 4 — Entropy Bonus:
            L_ent = β · H[π(·|s)]
            "Add a small bonus for high-entropy (random) policies to
            prevent premature convergence to suboptimal behaviors."

        Total: L = -L_clip + c1·L_v - c2·L_ent

        Args:
            obs:           (batch, 44) observations
            actions:       (batch, 17) actions taken
            old_log_probs: (batch,) log probs from OLD policy (stored during rollout)
            advantages:    (batch,) GAE advantage estimates
            returns:       (batch,) discounted + GAE returns for critic target

        Returns:
            total_loss:  scalar tensor (differentiable) — for .backward()
            info:        dict with individual loss components for logging
        """
        # ── Normalize advantages (CRITICAL for stability) ─────────────────────
        # WHY? Keeps gradient scale consistent across batches.
        # Without this, large rewards → large gradients → unstable training.
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ── Get new log probs, values, entropy ────────────────────────────────
        new_log_probs, values, entropy = self.evaluate(obs, actions)

        # ── Step 1: Probability ratio ─────────────────────────────────────────
        # Use log-space subtraction for numerical stability
        log_ratio = new_log_probs - old_log_probs
        ratio     = log_ratio.exp()                         # r(θ) = π_new / π_old

        # Debug: track approx KL divergence (Schulman's approximation)
        approx_kl = ((ratio - 1) - log_ratio).mean().item()

        # ── Step 2: Clipped Actor Loss ────────────────────────────────────────
        surr1      = ratio * advantages                     # Un-clipped objective
        surr2      = torch.clamp(ratio,
                                 1.0 - self.clip_eps,
                                 1.0 + self.clip_eps) * advantages  # Clipped objective
        actor_loss = -torch.min(surr1, surr2).mean()       # Take pessimistic (min)

        # ── Step 3: Value Loss ────────────────────────────────────────────────
        # MSE between critic output and target returns
        value_loss = F.mse_loss(values, returns)

        # ── Step 4: Entropy Bonus ─────────────────────────────────────────────
        entropy_loss = -entropy.mean()                      # Negative: we MAXIMIZE entropy

        # ── Total Loss ────────────────────────────────────────────────────────
        total_loss = (actor_loss
                      + self.value_coef  * value_loss
                      + self.entropy_coef * entropy_loss)

        # ── Info dict for logging ─────────────────────────────────────────────
        info = {
            "actor_loss":  actor_loss.item(),
            "value_loss":  value_loss.item(),
            "entropy":     (-entropy_loss).item(),   # Report positive entropy
            "approx_kl":   approx_kl,
            "total_loss":  total_loss.item(),
            "clip_frac":   ((ratio - 1.0).abs() > self.clip_eps).float().mean().item(),
        }

        return total_loss, info

    # ────────────────────────────────────────────────────────────────────────
    # SAVE / LOAD
    # ────────────────────────────────────────────────────────────────────────
    def save(self, path: str):
        """
        Save model weights to disk.

        Args:
            path: full file path, e.g. "checkpoints/policy_step_100000.pt"
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "actor_state":    self.actor.state_dict(),
            "critic_state":   self.critic.state_dict(),
            "log_std":        self.log_std.data,
            "obs_dim":        self.obs_dim,
            "act_dim":        self.act_dim,
        }, path)
        print(f"[ActorCritic] Saved to {path}")

    def load(self, path: str):
        """
        Load model weights from disk.

        Args:
            path: path to .pt checkpoint file

        DEBUGGING TIP:
            If you get shape mismatch errors: the obs_dim or act_dim
            in the checkpoint doesn't match the current model.
            Solution: make sure config.yaml matches what you trained with.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor_state"])
        self.critic.load_state_dict(checkpoint["critic_state"])
        self.log_std.data = checkpoint["log_std"].to(self.device)
        print(f"[ActorCritic] Loaded from {path}")

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ════════════════════════════════════════════════════════════════════════════
# QUICK SANITY TEST
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    """
    Run with:
        venv/bin/python models/policy.py

    Tests:
        1. Network builds with correct shapes
        2. get_action() returns correct shapes
        3. evaluate() returns correct shapes
        4. compute_ppo_loss() runs without error
        5. Loss is differentiable (backward works)
        6. Save/load round-trip works
    """
    import yaml, tempfile

    print("=" * 60)
    print("  ActorCritic — Sanity Test")
    print("=" * 60)

    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    OBS_DIM  = 44
    ACT_DIM  = 17
    BATCH    = 64
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Build model ──────────────────────────────────────────────────────────
    policy = ActorCritic(OBS_DIM, ACT_DIM, config)
    print(f"\nTotal trainable parameters: {policy.count_parameters():,}")

    # ── Test get_action ───────────────────────────────────────────────────────
    obs_np          = np.random.randn(OBS_DIM).astype(np.float32)
    action, lp, val = policy.get_action(obs_np)

    assert action.shape == (ACT_DIM,),  f"Bad action shape: {action.shape}"
    assert isinstance(lp,  float),      f"log_prob should be float: {type(lp)}"
    assert isinstance(val, float),      f"value should be float: {type(val)}"
    assert np.all(np.isfinite(action)),  "Action contains NaN/Inf!"
    print(f"\n[get_action]  action shape: {action.shape}  ✅")
    print(f"              log_prob:     {lp:.4f}")
    print(f"              value:        {val:.4f}")

    # ── Test evaluate ─────────────────────────────────────────────────────────
    obs_t  = torch.randn(BATCH, OBS_DIM).to(device)
    act_t  = torch.randn(BATCH, ACT_DIM).to(device)
    lps, vals, ent = policy.evaluate(obs_t, act_t)

    assert lps.shape  == (BATCH,), f"Bad log_probs shape: {lps.shape}"
    assert vals.shape == (BATCH,), f"Bad values shape: {vals.shape}"
    assert ent.shape  == (BATCH,), f"Bad entropy shape: {ent.shape}"
    print(f"\n[evaluate]    log_probs shape: {lps.shape}  ✅")
    print(f"              values shape:    {vals.shape}  ✅")
    print(f"              entropy mean:    {ent.mean().item():.4f}")

    # ── Test compute_ppo_loss ─────────────────────────────────────────────────
    old_lps = lps.detach()
    advs    = torch.randn(BATCH).to(device)
    rets    = torch.randn(BATCH).to(device)

    loss, info = policy.compute_ppo_loss(obs_t, act_t, old_lps, advs, rets)

    assert torch.isfinite(loss), f"Loss is NaN/Inf! {loss}"
    loss.backward()
    print(f"\n[ppo_loss]    total_loss:  {info['total_loss']:.4f}  ✅")
    print(f"              actor_loss:  {info['actor_loss']:.4f}")
    print(f"              value_loss:  {info['value_loss']:.4f}")
    print(f"              entropy:     {info['entropy']:.4f}")
    print(f"              approx_kl:   {info['approx_kl']:.6f}")
    print(f"              clip_frac:   {info['clip_frac']:.4f}")
    print(f"              backward():  ✅ (loss is differentiable)")

    # ── Test save / load ──────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "test_policy.pt")
        policy.save(ckpt_path)

        policy2 = ActorCritic(OBS_DIM, ACT_DIM, config)
        policy2.load(ckpt_path)

        # Verify loaded weights match
        a1 = policy.get_action_mean(obs_np)
        a2 = policy2.get_action_mean(obs_np)
        assert np.allclose(a1, a2, atol=1e-6), "Loaded weights don't match!"
        print(f"\n[save/load]   Round-trip check: ✅ (max diff: {np.abs(a1-a2).max():.2e})")

    print("\n" + "=" * 60)
    print("  🎉 ALL SANITY TESTS PASSED")
    print("=" * 60)
