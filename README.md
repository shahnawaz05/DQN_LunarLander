# DQN on LunarLander-v3

Deep Q-Network (**DQN (Deep Q-Network: Q-learning where \(Q(s,a)\) is approximated by a neural network)**) for the **LunarLander-v3** environment (Gymnasium + Box2D).

LunarLander is a harder control problem than CartPole:
- **State** is 8-dimensional (continuous values)
- **Actions** are 4 discrete engine controls
- Rewards are more complex and episodes are longer

## Environment

- **State (8D)**: `x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact`
- **Actions (4)**:
  - `0`: do nothing
  - `1`: fire left engine
  - `2`: fire main engine
  - `3`: fire right engine
- **Reward (high level)**:
  - positive for safe landing + being near the pad with low velocity
  - negative for crashing
  - small negative per step (encourages faster landing)

## Method

- **Neural network**: `8 → 128 → 128 → 4`
- **Experience replay**: large buffer (100k) for sparse/noisy rewards
- **Target network**: copied every N steps for stability
- **State normalization**: running mean/std, so the network sees inputs on similar scales
- **Training frequency**: update every 4 environment steps (common DQN trick for efficiency)

## Install

```bash
pip install -r requirements.txt
```

Box2D notes:
- On **Colab**, you may need:

```bash
sudo apt-get update -y
sudo apt-get install -y swig
pip install -r requirements.txt
```

## Run

Train:

```bash
python train.py --episodes 2000
```

Evaluate (greedy argmax policy):

```bash
python evaluate.py --episodes 10
```

Record a demo video (writes MP4 to `results/`):

```bash
python evaluate.py --episodes 10 --record
```

## Outputs

Training writes to `results/`:
- `trained_model.pt`
- `episode_rewards.json`
- `learning_curve.png`
- `success_rate.png`

Evaluation (optional):
- `landing_demo.mp4`

## Measuring success

Common practical checks:
- **Learning curve** should trend upward (returns become positive and stable).
- **Success rate** should approach 1.0 over a moving window.

This implementation logs a simple **success proxy** based on final returns (good landings tend to end with large positive reward).

## Results

From `results/episode_rewards.json`:

- **Environment**: `LunarLander-v3`  
- **Episodes run**: **1,037** (early-stopped when success rate hit threshold)  
- **Mean return (last 50 episodes)**: **254.5**  
- **Best episode return**: **316.7**  
- **Success rate (last 200 episodes, proxy)**: **0.95**  

Notes:
- The “success” signal here is a practical proxy derived from episode reward dynamics in LunarLander (good landings typically end with high positive return). It’s useful for tracking progress during training.
- In this run, the first time the 200-episode moving success rate reaches **0.95** is at the end of training (episode **1037**), which matches the early-stopping condition.

## Plots

After training:

![Learning Curve](results/learning_curve.png)
![Success Rate](results/success_rate.png)

## Demo

- `results/landing_demo.mp4`

