"""
evaluate.py — evaluate a trained DQN LunarLander agent and optionally record video.

Outputs:
- results/landing_demo.mp4 (if --record is enabled)

Note:
Recording needs ffmpeg. On Colab it typically works. On Windows you may need to install ffmpeg.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from agent import DQNAgent, DQNConfig


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def load_agent(model_path: Path, device: torch.device) -> DQNAgent:
    ckpt = torch.load(model_path, map_location=device)
    state_dim = int(ckpt["state_dim"])
    action_dim = int(ckpt["action_dim"])
    cfg = DQNConfig(**ckpt["cfg"]) if "cfg" in ckpt else DQNConfig()
    agent = DQNAgent(state_dim, action_dim, cfg, device=device)
    agent.load_state_dict(ckpt)
    agent.q.eval()
    return agent


def evaluate(episodes: int = 10, record: bool = False, seed: int = 123) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = RESULTS_DIR / "trained_model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing {model_path}. Train first: python train.py")

    agent = load_agent(model_path, device=device)

    env = gym.make("LunarLander-v2", render_mode="rgb_array" if record else None)
    if record:
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=str(RESULTS_DIR),
            name_prefix="landing_demo",
            episode_trigger=lambda ep: ep < 5,  # record first 5 eval episodes
        )

    returns: list[float] = []
    successes: list[int] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total = 0.0
        last_r = 0.0
        while not done:
            # greedy action: eps=0 (no exploration)
            agent.norm.update(obs)
            obs_n = agent.norm.normalize(obs).astype(np.float32)
            with torch.no_grad():
                x = torch.as_tensor(obs_n, dtype=torch.float32, device=device).unsqueeze(0)
                q = agent.q(x)
                action = int(q.argmax(dim=1).item())

            obs, r, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += float(r)
            last_r = float(r)

        returns.append(total)
        success = 1 if (total >= 200.0 or last_r >= 100.0) else 0
        successes.append(success)
        print(f"Eval episode {ep+1}/{episodes} | return: {total:.1f} | success(proxy): {success}")

    env.close()

    print(f"\nMean return: {float(np.mean(returns)):.1f}")
    print(f"Success rate (proxy): {float(np.mean(successes)):.2f}")

    # RecordVideo names files like landing_demo-episode-0.mp4; normalize to landing_demo.mp4 if present
    if record:
        mp4s = sorted(RESULTS_DIR.glob("landing_demo*.mp4"))
        if mp4s:
            # Keep the first file as a stable name if possible
            stable = RESULTS_DIR / "landing_demo.mp4"
            if mp4s[0] != stable:
                try:
                    mp4s[0].replace(stable)
                except Exception:
                    pass
            if stable.is_file():
                print(f"Saved: {stable}")
            else:
                print(f"Saved video(s) in: {RESULTS_DIR}")


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate trained DQN on LunarLander-v2")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--record", action="store_true", help="Record first 5 episodes to MP4")
    args = p.parse_args()

    evaluate(episodes=args.episodes, record=args.record)


if __name__ == "__main__":
    main()

