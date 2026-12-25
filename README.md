# DQN_LunarLander

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Deep Q-Network written from scratch in PyTorch for Gymnasium's LunarLander-v3: an 8 dimensional continuous state, 4 engine actions, and a shaped reward that punishes crashes and fuel use. Compared with [Deep-QNetwork_Cartpole](https://github.com/shahnawaz05/Deep-QNetwork_Cartpole), it adds the pieces DQN needs on a harder task: a large replay buffer, running state normalisation and less frequent updates.

![Episode return during training](results/learning_curve.png)

## Results

One training run, stopped early once 95% of the last 200 episodes were landings.

| Measure | Value |
|---|:-:|
| Episodes until the early stop | 1,037 |
| 100 episode mean return reaches 200 ("solved") | episode 872 |
| Mean return, last 100 episodes | 257.0 |
| Best episode return | 316.7 |
| Landing rate, last 200 episodes | 95% |

An episode counts as a landing when its return is at least 200 or its final reward is at least 100 (the environment gives +100 for coming to rest). This is a proxy computed from rewards, not a check of the lander's position.

![Landing rate over a 200 episode window](results/success_rate.png)

A recording of the trained policy is in [`results/landing_demo.mp4`](results/landing_demo.mp4).

## Method

- **Network** ([`agent.py`](agent.py)): MLP 8 → 128 → 128 → 4.
- **Replay**: 100,000 transitions, minibatches of 64, one update every 4 environment steps.
- **Targets**: a target network copied every 2,000 steps, γ = 0.99, MSE loss, Adam at 5e-4, gradient norm clipped at 10.
- **Exploration**: ε greedy, decaying linearly from 1.0 to 0.01 over 1,000 episodes.
- **Normalisation**: running mean and standard deviation of the state, saved with the model.

## Running it

```bash
pip install -r requirements.txt    # Box2D may need swig: pip install swig, or apt-get install swig on Colab
python train.py --episodes 2000    # stops early at a 95% landing rate
python evaluate.py --episodes 10   # greedy evaluation, add --record to save an MP4
```

## Repository

```
agent.py        Q network, replay buffer, state normalisation, DQN update
train.py        training loop with early stopping, metrics and plots
evaluate.py     greedy evaluation and video recording
results/        trained model, episode returns and landing flags, plots, demo video
```

## Limitations

- A single seed.
- Training stops at the landing threshold, so the result is the first policy that met it, not the best one this setup can reach.

## License

MIT

Shah Nawaz Ali Asghar · shahnawazaliasghar@gmail.com
