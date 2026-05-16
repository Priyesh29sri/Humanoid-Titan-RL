# Humanoid Titan RL: Stable Locomotion via GAIL & PPO

A high-performance Reinforcement Learning implementation for the PyBullet Humanoid environment. This project demonstrates the journey from a random ragdoll to a stable, bipedal walker using Generative Adversarial Imitation Learning (GAIL) and Proximal Policy Optimization (PPO).

![Training Dashboard](logs/plots/training_dashboard.png)

## 🚀 Key Features
- **GAIL Integration:** Uses expert demonstrations to shape rewards for natural, human-like walking.
- **PPO Optimization:** Stable policy gradients with KL-divergence early stopping.
- **Persistence System:** Custom saving/loading for observation normalization (`obs_rms`) to ensure evaluation matches training.
- **HD Cinematic Rendering:** 1080p video generation with torso-tracking cameras and custom "Neon-Cyborg" aesthetics.

## 🛠 Tech Stack
- **Engine:** PyBullet (Physics)
- **Framework:** Gymnasium (RL Interface)
- **Brains:** PyTorch (Neural Networks)
- **Algorithm:** PPO + GAIL

## 📦 Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/Humanoid-Titan-RL.git
   cd Humanoid-Titan-RL
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage
### Train the Agent
To start training from scratch:
```bash
python main.py --train
```

To resume from the final checkpoint:
```bash
python main.py --train --checkpoint checkpoints/policy_final.pt
```

### Evaluate & Render
Generate a 1080p cinematic video of the walker:
```bash
python main.py --video --checkpoint checkpoints/policy_final.pt
```

### Plot Results
Generate the training dashboard:
```bash
python main.py --plot
```

## 📊 Results (20M Steps)
- **Mean Return:** ~415.0 (Transitioned from -50.0).
- **Stability:** Reduced falls from 70/33s to **7/33s**.
- **Max Continuous Walk:** ~6+ seconds of uninterrupted gait.

## 📜 License
MIT License
