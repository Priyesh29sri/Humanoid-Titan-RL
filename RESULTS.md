# Project Results & Milestones

This file documents the training evolution and key performance indicators of the Humanoid Titan RL agent.

## 📈 Training Summary
- **Total Timesteps:** 20,500,000 steps
- **Algorithm:** PPO + GAIL
- **Reward Curve:** Final converged Mean Return of **415.11**.

## 🚩 Key Breakthroughs
1. **The Normalization Fix:** Resolving the training/evaluation scale mismatch was the turning point that allowed the robot to balance in videos.
2. **KL Early Stopping:** Preventing the policy from "exploding" during high-entropy phases allowed for much deeper training without regression.
3. **Resumed Learning:** Successfully reloading the policy for a second 10M step run allowed the robot to transition from "stumbling" to "walking."

## ⏱ Evolution Timeline
- **Step 0:** Random spasming. Return: -48.2
- **Step 7.2M:** Balance discovered. Robot can stand for 2+ seconds.
- **Step 10.5M:** First steps. Stumbling forward gait established.
- **Step 20.5M:** Stable walking. 90% reduction in falls.

## 🎥 Evaluation Metrics (Final Policy)
- **Video Duration:** 33 seconds (2000 frames)
- **Total Falls:** 7
- **Best Continuous Run:** Frame 607 to Frame 1087 (~8 seconds of walking).

---
*Generated automatically by the Titan RL Pipeline.*
