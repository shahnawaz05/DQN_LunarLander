"""
train.py — Train DQN on LunarLander-v2

What happens in this file (beginner-friendly):

1) Create the environment "LunarLander-v2".
2) For each episode:
   - pick actions using epsilon-greedy (exploration rate ε decays over time)
   - store transitions (s, a, r, s', done) in replay buffer
   - every few steps, sample a mini-batch from replay and do a DQN update
3) Track metrics:
   - episode return (total reward per episode)
   - success rate (percentage of recent episodes that ended in a "good landing")
4) Save results:
   - results/episode_rewards.json (raw returns + success flags)
   - results/learning_curve.png
   - results/success_rate.png
   - results/trained_model.pt

Compute note:
LunarLander is significantly heavier than CartPole. Training to strong performance can take
1–3 hours on CPU. Colab is recommended.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from agent import DQNAgent, DQNConfig


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def moving_average(x: list[float], window: int) -> list[float]:
    if len(x) < window:
        return []
    arr = np.asarray(x, dtype=np.float32)
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(arr, kernel, mode="valid").tolist()


def train(
    episodes: int = 2000,
    seed: int = 42,
    early_stop_success_rate: float = 0.95,
    success_window: int = 200,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("LunarLander-v2")
    env.reset(seed=seed)
    env.action_space.seed(seed)

    state_dim = env.observation_space.shape[0]  # 8
    action_dim = int(env.action_space.n)  # 4

    cfg = DQNConfig()
    agent = DQNAgent(state_dim, action_dim, cfg, device=device)

    episode_returns: list[float] = []
    episode_success: list[int] = []  # 1=success, 0=not
    losses: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total = 0.0
        last_reward = 0.0

        eps = agent.epsilon(ep)
        while not done:
            action = agent.act(obs, eps=eps, env_action_sample=env.action_space.sample)
            next_obs, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.observe(obs, action, float(r), next_obs, bool(done))
            loss = agent.maybe_train()
            if loss is not None:
                losses.append(loss)

            total += float(r)
            last_reward = float(r)
            obs = next_obs

        # Simple success heuristic:
        # In LunarLander-v2, successful landings typically end with a large positive final reward,
        # while crashes end negative. This is not perfect, but it's a practical proxy.
        success = 1 if (total >= 200.0 or last_reward >= 100.0) else 0

        episode_returns.append(total)
        episode_success.append(success)

        if (ep + 1) % 50 == 0:
            tail = episode_returns[-50:]
            succ_tail = episode_success[-success_window:] if len(episode_success) >= success_window else episode_success
            succ_rate = float(np.mean(succ_tail)) if succ_tail else 0.0
            print(
                f"Episode {ep+1}/{episodes} | "
                f"mean_return(last50)={float(np.mean(tail)):.1f} | "
                f"eps={eps:.3f} | "
                f"success_rate(last{len(succ_tail)})={succ_rate:.2f}"
            )

        # Early stopping based on recent success rate
        if len(episode_success) >= success_window:
            succ_rate = float(np.mean(episode_success[-success_window:]))
            if succ_rate >= early_stop_success_rate:
                print(f"\nEarly stop: success_rate(last{success_window})={succ_rate:.2f} ≥ {early_stop_success_rate:.2f}")
                break

    env.close()

    # Save model
    torch.save(agent.state_dict(), RESULTS_DIR / "trained_model.pt")

    # Save metrics
    metrics = {
        "env_id": "LunarLander-v2",
        "episodes_ran": len(episode_returns),
        "episode_returns": episode_returns,
        "episode_success": episode_success,
        "mean_return_last50": float(np.mean(episode_returns[-50:])) if len(episode_returns) >= 50 else float(np.mean(episode_returns)),
        "success_rate_last200": float(np.mean(episode_success[-200:])) if len(episode_success) >= 200 else float(np.mean(episode_success)),
        "cfg": cfg.__dict__,
        "device": str(device),
    }
    (RESULTS_DIR / "episode_rewards.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Plot learning curve
    plt.figure(figsize=(10, 5))
    plt.plot(episode_returns, alpha=0.5, label="Episode return")
    ma = moving_average(episode_returns, window=50)
    if ma:
        plt.plot(range(49, 49 + len(ma)), ma, linewidth=2.0, label="Moving avg (50)")
    plt.axhline(200, color="g", linestyle="--", label="Typical good-landing return (~200)")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("DQN on LunarLander-v2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "learning_curve.png", dpi=150)
    plt.close()

    # Plot success rate (moving average)
    plt.figure(figsize=(10, 5))
    succ = np.asarray(episode_success, dtype=np.float32)
    if len(succ) >= 200:
        succ_ma = np.convolve(succ, np.ones(200) / 200, mode="valid")
        plt.plot(range(199, 199 + len(succ_ma)), succ_ma, label="Success rate MA(200)")
    else:
        plt.plot(np.cumsum(succ) / np.arange(1, len(succ) + 1), label="Cumulative success rate")
    plt.ylim(0.0, 1.0)
    plt.xlabel("Episode")
    plt.ylabel("Success rate")
    plt.title("Landing success rate (proxy) on LunarLander-v2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "success_rate.png", dpi=150)
    plt.close()

    print(f"\nSaved: {RESULTS_DIR / 'trained_model.pt'}")
    print(f"Saved: {RESULTS_DIR / 'episode_rewards.json'}")
    print(f"Saved: {RESULTS_DIR / 'learning_curve.png'}")
    print(f"Saved: {RESULTS_DIR / 'success_rate.png'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train DQN on LunarLander-v2")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--early-stop-success-rate", type=float, default=0.95)
    p.add_argument("--success-window", type=int, default=200)
    args = p.parse_args()

    os.chdir(ROOT)
    train(
        episodes=args.episodes,
        seed=args.seed,
        early_stop_success_rate=args.early_stop_success_rate,
        success_window=args.success_window,
    )


if __name__ == "__main__":
    main()

