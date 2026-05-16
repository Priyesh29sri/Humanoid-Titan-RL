"""
models/discriminator.py
=======================
GAIL Discriminator Network — the "judge" that drives the reward signal.

HOW GAIL WORKS (Full Picture):
  ┌─────────────────────────────────────────────────────────────────┐
  │  Expert Data (pre-collected)     Policy Rollouts (live)         │
  │  (s_e, a_e) pairs               (s_p, a_p) pairs               │
  │        │                               │                        │
  │        └───────────┬───────────────────┘                        │
  │                    ▼                                             │
  │          DISCRIMINATOR D(s, a)                                  │
  │          "Is this (state, action) expert or not?"               │
  │                    │                                             │
  │          Train D to say:                                         │
  │            expert pairs → D ≈ 1                                 │
  │            policy pairs → D ≈ 0                                 │
  │                    │                                             │
  │          GAIL Reward = -log(1 - D(s_p, a_p))                   │
  │          "How much did the robot fool the discriminator?"        │
  │                    │                                             │
  │          Feed reward to PPO agent                               │
  │          PPO updates policy to MAXIMIZE GAIL reward             │
  │          = robot learns to mimic expert                         │
  └─────────────────────────────────────────────────────────────────┘

ARCHITECTURE:
  Input:  concat(obs, action) → (44 + 17,) = (61,)
  MLP:    Linear(61→256) → Tanh → Linear(256→256) → Tanh
  Output: Linear(256→1)  → Sigmoid → D(s,a) ∈ (0,1)

GRADIENT PENALTY (WGAN-GP style):
  Prevents the discriminator from becoming "too perfect" too fast,
  which would saturate the reward and kill learning gradients.
  Penalizes ||∇D(interpolated)||² ≠ 1

DEBUGGING TIPS:
  - If D always outputs ~0.5: discriminator not learning → check learning rate
  - If D always outputs ~1.0 or ~0.0: discriminator too powerful → add grad penalty
  - If reward NaN: D outputting exactly 0 → log(0) = -inf → add epsilon clamp
  - If policy doesn't improve: GAIL reward scale too low → increase reward_scale
"""

import torch                          # Tensor operations
import torch.nn as nn                 # Neural network layers
import torch.nn.functional as F       # Functional API (sigmoid, etc.)
import numpy as np                    # Numpy utilities
import os                             # Path handling


# ════════════════════════════════════════════════════════════════════════════
# UTILITY: Spectral Normalization wrapper (optional but stabilizing)
# ════════════════════════════════════════════════════════════════════════════
def apply_spectral_norm(module: nn.Module, use: bool = True) -> nn.Module:
    """
    WHAT IT IS (simple):
        Automatically limits how much the discriminator can change its
        output — prevents it from making extreme confident predictions.

    WHAT IT IS (technical):
        Constrains the Lipschitz constant of each layer by normalizing
        the weight matrix by its largest singular value.
        Alternative/complement to gradient penalty for training stability.

    WHY WE USE IT:
        Without regularization, the discriminator can "memorize" the
        difference between expert and policy data in the first few
        updates, leaving no useful gradient for the policy to learn from.

    Args:
        module: nn.Linear layer to wrap
        use:    if False, returns module unchanged (controlled by config)
    """
    if use and isinstance(module, nn.Linear):
        return nn.utils.spectral_norm(module)
    return module


# ════════════════════════════════════════════════════════════════════════════
# MAIN CLASS: Discriminator
# ════════════════════════════════════════════════════════════════════════════
class Discriminator(nn.Module):
    """
    WHAT IT IS (simple):
        A neural network that watches (state, action) pairs and judges
        "Is this how an expert would behave?" — output 1=expert, 0=policy.

    WHAT IT IS (technical):
        MLP binary classifier on concatenated (obs, action) pairs.
        Trained with Binary Cross-Entropy to distinguish expert from
        policy trajectories. Its output, transformed by -log(1 - D(s,a)),
        serves as the GAIL reward signal for the PPO policy.

    WHERE IT IS USED:
        - training/gail_trainer.py: update_discriminator() called each iteration
        - training/gail_trainer.py: compute_gail_reward() called each rollout step
        - main.py: to save/load along with the policy
    """

    def __init__(self, obs_dim: int, act_dim: int, config: dict):
        """
        Args:
            obs_dim: observation space dimension (44)
            act_dim: action space dimension (17)
            config:  full config dict (uses config['gail'])
        """
        super().__init__()

        # ── Read GAIL config ─────────────────────────────────────────────────
        gail_cfg      = config["gail"]
        hidden_size   = gail_cfg["disc_hidden_size"]     # 256
        use_grad_pen  = gail_cfg["gradient_penalty"]     # True
        self.gp_lambda = gail_cfg["gp_lambda"]           # 10.0
        self.reward_scale = config["gail"]["reward_scale"]  # 1.0

        # ── Dimensions ───────────────────────────────────────────────────────
        self.obs_dim  = obs_dim
        self.act_dim  = act_dim
        self.input_dim = obs_dim + act_dim   # 61: concat(obs, action)
        self.use_grad_penalty = use_grad_pen

        # ── Device ───────────────────────────────────────────────────────────
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ── Build discriminator MLP ──────────────────────────────────────────
        # Layer 1: (61 → 256) with Tanh activation
        # WHY Tanh (not ReLU)? Tanh is bounded [-1,1] → more stable gradients
        # for discriminator than unbounded ReLU activations.
        l1 = nn.Linear(self.input_dim, hidden_size)
        l2 = nn.Linear(hidden_size,    hidden_size)
        l3 = nn.Linear(hidden_size,    1)

        # ── Weight initialization ────────────────────────────────────────────
        # Use smaller gain for discriminator (0.1) to start with near-zero output
        # This prevents early "mode collapse" where D immediately saturates
        for layer in [l1, l2]:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.constant_(layer.bias, 0.0)

        nn.init.orthogonal_(l3.weight, gain=0.01)  # Near-zero output at start
        nn.init.constant_(l3.bias, 0.0)

        # ── Assemble the network ─────────────────────────────────────────────
        self.net = nn.Sequential(
            l1,              # Linear(61 → 256)
            nn.Tanh(),       # Bounded activation
            l2,              # Linear(256 → 256)
            nn.Tanh(),       # Bounded activation
            l3,              # Linear(256 → 1)
            # NO Sigmoid here! We apply it explicitly to control numerical precision
            # (using BCEWithLogitsLoss instead of BCELoss avoids log(0) issues)
        )

        self.to(self.device)

        print(f"[Discriminator] Created on device: {self.device}")
        print(f"[Discriminator] input_dim={self.input_dim} ({obs_dim}+{act_dim})")
        print(f"[Discriminator] Total params: {sum(p.numel() for p in self.parameters()):,}")
        print(f"[Discriminator] Gradient penalty: {self.use_grad_penalty} (λ={self.gp_lambda})")

    # ────────────────────────────────────────────────────────────────────────
    # FORWARD PASS: Raw logit output
    # ────────────────────────────────────────────────────────────────────────
    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Compute discriminator logit (BEFORE sigmoid).

        WHY return logit and not probability?
            BCEWithLogitsLoss(logit, target) is numerically stabler than
            BCELoss(sigmoid(logit), target) because it combines sigmoid
            and log in a fused, numerically safe way.

        Args:
            obs:    tensor (batch, 44) — normalized observations
            action: tensor (batch, 17) — actions taken by agent

        Returns:
            logit: tensor (batch, 1) — raw output before sigmoid
        """
        # Concatenate state and action into single input vector
        # (batch, 44) + (batch, 17) → (batch, 61)
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)   # (batch, 1)

    # ────────────────────────────────────────────────────────────────────────
    # PREDICT: Get probability D(s,a) ∈ (0,1)
    # ────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Get discriminator probability D(s,a) after sigmoid.
        Use this for GAIL reward computation (not for loss computation).

        Args:
            obs:    tensor (batch, 44)
            action: tensor (batch, 17)

        Returns:
            probs: tensor (batch, 1), values in (0, 1)
        """
        logits = self.forward(obs, action)
        return torch.sigmoid(logits)

    # ────────────────────────────────────────────────────────────────────────
    # COMPUTE GAIL REWARD
    # ────────────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def compute_reward(self,
                       obs:    np.ndarray,
                       action: np.ndarray) -> float:
        """
        Compute the GAIL reward for a single (obs, action) pair.

        REWARD DERIVATION:
        ─────────────────
        Original GAIL paper (Ho & Ermon, 2016):
          r(s,a) = -log(1 - D(s,a))

        As D(s,a) → 1 (expert-like):   -log(0) → +∞  (large reward)
        As D(s,a) → 0 (clearly policy): -log(1) = 0   (zero reward)

        Alternative (AIRL-style, more stable):
          r(s,a) = log D(s,a) - log(1 - D(s,a))

        We use a clamped version to prevent log(0) = -inf:
          D_clamped = clamp(D, ε, 1-ε)   where ε = 1e-8

        Args:
            obs:    numpy (44,) — single observation
            action: numpy (17,) — single action

        Returns:
            reward: float — GAIL reward for this (s, a) pair
        """
        obs_t    = torch.FloatTensor(obs).unsqueeze(0).to(self.device)    # (1, 44)
        action_t = torch.FloatTensor(action).unsqueeze(0).to(self.device) # (1, 17)

        # Get probability score
        d          = self.predict(obs_t, action_t).squeeze()   # scalar tensor

        # Clamp to avoid log(0) or log(1) instability
        d_clamped  = d.clamp(1e-8, 1 - 1e-8)

        # GAIL reward: -log(1 - D(s,a))
        reward     = -torch.log(1.0 - d_clamped)

        # Scale reward (from config: reward_scale=1.0)
        reward     = self.reward_scale * reward.item()

        return reward

    @torch.no_grad()
    def compute_reward_batch(self,
                             obs:    torch.Tensor,
                             action: torch.Tensor) -> torch.Tensor:
        """
        Compute GAIL rewards for a batch of (obs, action) pairs.
        More efficient than calling compute_reward() in a loop.

        Args:
            obs:    tensor (batch, 44)
            action: tensor (batch, 17)

        Returns:
            rewards: tensor (batch,)
        """
        d         = self.predict(obs, action).squeeze(-1)   # (batch,)
        d_clamped = d.clamp(1e-8, 1 - 1e-8)
        rewards   = -torch.log(1.0 - d_clamped)
        return (self.reward_scale * rewards)

    # ────────────────────────────────────────────────────────────────────────
    # GRADIENT PENALTY (WGAN-GP style)
    # ────────────────────────────────────────────────────────────────────────
    def _gradient_penalty(self,
                          expert_obs:    torch.Tensor,
                          expert_act:    torch.Tensor,
                          policy_obs:    torch.Tensor,
                          policy_act:    torch.Tensor) -> torch.Tensor:
        """
        WHAT IT IS (simple):
            Force the discriminator to have gradients with magnitude ≈ 1
            everywhere — this keeps training smooth and prevents the
            discriminator from becoming too "sharp" or "flat".

        WHAT IT IS (technical):
            WGAN gradient penalty (Gulrajani et al., 2017):
            1. Create interpolated samples between expert and policy
            2. Compute discriminator output on interpolated samples
            3. Compute gradient of output w.r.t. interpolated input
            4. Penalize deviation from gradient norm = 1:
               GP = λ · E[(||∇D(x̂)||₂ - 1)²]

        WHY WE USE IT:
            Without GP, discriminator can get "too confident" and
            output near-perfect 0/1 predictions, leading to:
              - reward = -log(1-1) = +inf  → NaN gradients
              - reward = -log(1-0) = 0     → no learning signal

        Args:
            expert_obs/act: expert (state, action) tensors (batch, dim)
            policy_obs/act: policy (state, action) tensors (batch, dim)

        Returns:
            gp_loss: scalar tensor (gradient penalty term)
        """
        batch_size  = expert_obs.size(0)

        # ── Step 1: Random interpolation coefficient α ∈ [0,1] ──────────────
        # Each sample in the batch gets its own α
        alpha       = torch.rand(batch_size, 1, device=self.device)

        # ── Step 2: Interpolate between expert and policy observations/actions ─
        interp_obs  = (alpha * expert_obs + (1 - alpha) * policy_obs).requires_grad_(True)
        interp_act  = (alpha * expert_act + (1 - alpha) * policy_act).requires_grad_(True)

        # ── Step 3: Forward pass on interpolated data ────────────────────────
        interp_out  = self.forward(interp_obs, interp_act)   # (batch, 1)

        # ── Step 4: Compute gradient of output w.r.t. interpolated input ─────
        # We need to differentiate through interpolated inputs
        gradients = torch.autograd.grad(
            outputs      = interp_out,
            inputs       = [interp_obs, interp_act],  # grad w.r.t. both
            grad_outputs = torch.ones_like(interp_out),
            create_graph = True,                       # Keep for higher-order gradients
            retain_graph = True,
        )

        # ── Step 5: Compute gradient norm ────────────────────────────────────
        # Concatenate gradients from obs and action, then compute L2 norm
        grad_obs, grad_act = gradients
        grad_cat    = torch.cat([grad_obs, grad_act], dim=-1)   # (batch, 61)
        grad_norm   = grad_cat.norm(2, dim=1)                   # (batch,)

        # ── Step 6: Penalty = E[(||grad|| - 1)²] ─────────────────────────────
        gp_loss     = ((grad_norm - 1.0) ** 2).mean()

        return gp_loss

    # ────────────────────────────────────────────────────────────────────────
    # COMPUTE DISCRIMINATOR LOSS
    # ────────────────────────────────────────────────────────────────────────
    def compute_disc_loss(self,
                          expert_obs:    torch.Tensor,
                          expert_act:    torch.Tensor,
                          policy_obs:    torch.Tensor,
                          policy_act:    torch.Tensor):
        """
        Compute the full discriminator training loss.

        LOSS BREAKDOWN:
        ───────────────
        L = L_expert + L_policy + λ·GP

        L_expert = BCEWithLogits(D(s_e, a_e), label=1)
                 = -log D(s_e, a_e)
                 = "Penalize if D says expert data is fake"

        L_policy = BCEWithLogits(D(s_p, a_p), label=0)
                 = -log(1 - D(s_p, a_p))
                 = "Penalize if D says policy data is expert"

        GP       = gradient penalty (optional, from config)

        WHAT "WINNING" LOOKS LIKE:
            After training, ideally:
              - D(expert data) ≈ 0.7–0.9   (not 1.0 — that's overfitting)
              - D(policy data) ≈ 0.1–0.3   (not 0.0 — that's mode collapse)
              - As policy improves: D(policy) → 0.5

        Args:
            expert_obs: (batch, 44) expert observations
            expert_act: (batch, 17) expert actions
            policy_obs: (batch, 44) policy observations
            policy_act: (batch, 17) policy actions

        Returns:
            total_loss: scalar tensor
            info:       dict with loss components for logging
        """
        batch_size = expert_obs.size(0)

        # ── Labels: expert=1, policy=0 ────────────────────────────────────────
        # Smooth labels slightly to prevent D from being overconfident:
        #   expert label: 0.9 (not 1.0)  → label smoothing trick
        #   policy label: 0.1 (not 0.0)
        # WHY? Hard labels cause saturated sigmoid → vanishing gradients
        expert_labels = torch.full((batch_size, 1), 0.9,
                                   device=self.device, dtype=torch.float32)
        policy_labels = torch.full((batch_size, 1), 0.1,
                                   device=self.device, dtype=torch.float32)

        # ── Forward passes ────────────────────────────────────────────────────
        expert_logits = self.forward(expert_obs, expert_act)   # (batch, 1)
        policy_logits = self.forward(policy_obs, policy_act)   # (batch, 1)

        # ── BCE losses ────────────────────────────────────────────────────────
        # BCEWithLogitsLoss is numerically stable (fuses sigmoid + log)
        bce = nn.BCEWithLogitsLoss()
        expert_loss = bce(expert_logits, expert_labels)   # D(expert) → 1
        policy_loss = bce(policy_logits, policy_labels)   # D(policy) → 0

        disc_loss   = expert_loss + policy_loss

        # ── Gradient Penalty (optional) ───────────────────────────────────────
        gp_loss     = torch.tensor(0.0, device=self.device)
        if self.use_grad_penalty:
            gp_loss = self._gradient_penalty(
                expert_obs, expert_act,
                policy_obs, policy_act
            )

        # ── Total Loss ────────────────────────────────────────────────────────
        total_loss  = disc_loss + self.gp_lambda * gp_loss

        # ── Logging info ──────────────────────────────────────────────────────
        with torch.no_grad():
            expert_acc = (torch.sigmoid(expert_logits) > 0.5).float().mean().item()
            policy_acc = (torch.sigmoid(policy_logits) < 0.5).float().mean().item()
            expert_d   = torch.sigmoid(expert_logits).mean().item()
            policy_d   = torch.sigmoid(policy_logits).mean().item()

        info = {
            "disc_loss":    disc_loss.item(),
            "expert_loss":  expert_loss.item(),
            "policy_loss":  policy_loss.item(),
            "gp_loss":      gp_loss.item(),
            "total_loss":   total_loss.item(),
            "expert_D":     expert_d,     # D output on expert data (want ≈0.9)
            "policy_D":     policy_d,     # D output on policy data (want ≈0.1)
            "expert_acc":   expert_acc,   # % correctly classified as expert
            "policy_acc":   policy_acc,   # % correctly classified as policy
        }

        return total_loss, info

    # ────────────────────────────────────────────────────────────────────────
    # SAVE / LOAD
    # ────────────────────────────────────────────────────────────────────────
    def save(self, path: str):
        """Save discriminator weights to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "disc_state": self.net.state_dict(),
            "obs_dim":    self.obs_dim,
            "act_dim":    self.act_dim,
        }, path)
        print(f"[Discriminator] Saved to {path}")

    def load(self, path: str):
        """Load discriminator weights from disk."""
        checkpoint = torch.load(path, map_location=self.device)
        self.net.load_state_dict(checkpoint["disc_state"])
        print(f"[Discriminator] Loaded from {path}")

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ════════════════════════════════════════════════════════════════════════════
# QUICK SANITY TEST
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    """
    Run with:
        venv/bin/python models/discriminator.py

    Tests:
        1. Discriminator builds with correct shapes
        2. forward() returns logit shape (batch, 1)
        3. predict() returns probabilities in (0, 1)
        4. compute_reward() returns scalar float
        5. compute_disc_loss() runs with gradient penalty
        6. Loss is differentiable (backward works)
        7. Expert D > Policy D (sanity: D prefers expert label)
        8. Save / load round-trip works
    """
    import yaml, tempfile

    print("=" * 60)
    print("  Discriminator — Sanity Test")
    print("=" * 60)

    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    OBS_DIM = 44
    ACT_DIM = 17
    BATCH   = 32
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Build discriminator ───────────────────────────────────────────────────
    disc = Discriminator(OBS_DIM, ACT_DIM, config)
    print(f"\nTotal trainable parameters: {disc.count_parameters():,}")

    # ── Test forward (logit output) ───────────────────────────────────────────
    obs_t  = torch.randn(BATCH, OBS_DIM).to(device)
    act_t  = torch.randn(BATCH, ACT_DIM).to(device)
    logits = disc.forward(obs_t, act_t)

    assert logits.shape == (BATCH, 1), f"Bad logit shape: {logits.shape}"
    print(f"\n[forward]     logit shape: {logits.shape}  ✅")
    print(f"              logit range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")

    # ── Test predict (probability output) ─────────────────────────────────────
    probs = disc.predict(obs_t, act_t)
    assert probs.shape == (BATCH, 1),       f"Bad prob shape: {probs.shape}"
    assert (probs >= 0).all() and (probs <= 1).all(), "Probs out of [0,1]!"
    print(f"\n[predict]     prob shape: {probs.shape}  ✅")
    print(f"              prob range: [{probs.min().item():.4f}, {probs.max().item():.4f}]")

    # ── Test compute_reward ───────────────────────────────────────────────────
    obs_np  = np.random.randn(OBS_DIM).astype(np.float32)
    act_np  = np.random.randn(ACT_DIM).astype(np.float32)
    reward  = disc.compute_reward(obs_np, act_np)

    assert isinstance(reward, float), f"Reward should be float: {type(reward)}"
    assert np.isfinite(reward),       f"Reward is NaN/Inf: {reward}"
    print(f"\n[reward]      GAIL reward: {reward:.6f}  ✅")

    # ── Test compute_disc_loss with gradient penalty ───────────────────────────
    expert_obs = torch.randn(BATCH, OBS_DIM).to(device)
    expert_act = torch.randn(BATCH, ACT_DIM).to(device)
    policy_obs = torch.randn(BATCH, OBS_DIM).to(device)
    policy_act = torch.randn(BATCH, ACT_DIM).to(device)

    opt   = torch.optim.Adam(disc.parameters(), lr=3e-4)
    opt.zero_grad()
    loss, info = disc.compute_disc_loss(expert_obs, expert_act,
                                        policy_obs, policy_act)
    assert torch.isfinite(loss), f"Loss is NaN/Inf: {loss}"
    loss.backward()
    opt.step()

    print(f"\n[disc_loss]   total_loss:  {info['total_loss']:.4f}  ✅")
    print(f"              expert_loss: {info['expert_loss']:.4f}")
    print(f"              policy_loss: {info['policy_loss']:.4f}")
    print(f"              gp_loss:     {info['gp_loss']:.4f}")
    print(f"              expert D:    {info['expert_D']:.4f}  (target ≈ 0.9)")
    print(f"              policy D:    {info['policy_D']:.4f}  (target ≈ 0.1)")
    print(f"              expert acc:  {info['expert_acc']:.2%}")
    print(f"              policy acc:  {info['policy_acc']:.2%}")
    print(f"              backward():  ✅ (loss is differentiable)")

    # ── Simulate learning: after many updates D(expert) >> D(policy) ─────────
    # Run 50 steps with real labels to verify D learns to distinguish
    opt2 = torch.optim.Adam(disc.parameters(), lr=3e-4)
    for _ in range(50):
        opt2.zero_grad()
        l, _ = disc.compute_disc_loss(expert_obs, expert_act, policy_obs, policy_act)
        l.backward()
        opt2.step()

    with torch.no_grad():
        e_score = disc.predict(expert_obs, expert_act).mean().item()
        p_score = disc.predict(policy_obs, policy_act).mean().item()

    print(f"\n[learning]    After 50 steps:")
    print(f"              expert D: {e_score:.4f}  (should be high)")
    print(f"              policy D: {p_score:.4f}  (should be low)")
    assert e_score > p_score, "Discriminator failed to learn distinction!"
    print(f"              expert D > policy D: ✅")

    # ── Test save / load ──────────────────────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_disc.pt")
        disc.save(path)
        disc2 = Discriminator(OBS_DIM, ACT_DIM, config)
        disc2.load(path)
        r1 = disc.compute_reward(obs_np, act_np)
        r2 = disc2.compute_reward(obs_np, act_np)
        assert abs(r1 - r2) < 1e-5, f"Loaded disc gives different reward: {r1} vs {r2}"
        print(f"\n[save/load]   Round-trip check: ✅ (diff: {abs(r1-r2):.2e})")

    print("\n" + "=" * 60)
    print("  🎉 ALL SANITY TESTS PASSED")
    print("=" * 60)
