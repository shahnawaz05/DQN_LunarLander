"""
agent.py — DQN agent for LunarLander-v2

What this file contains (beginner-friendly):

- DQN (Deep Q-Network: a neural network that predicts Q(s,a), the expected future reward for taking
  action a in state s).

- Replay Buffer (experience replay: we store past transitions and train on random mini-batches).
  This helps because consecutive steps in RL are highly correlated.

- Target Network (a slowly updated copy of the Q-network). DQN uses "bootstrapping"
  (learning targets depend on Q estimates). The target network makes that target change slower,
  improving stability.

- State Normalization (scaling the 8D state to a more consistent range). Neural networks tend to
  train more stably when inputs have similar scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP: 8 → 128 → 128 → 4 for LunarLander."""

    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNConfig:
    lr: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_size: int = 100_000
    min_replay_size: int = 5_000

    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay_episodes: int = 1000

    target_update_every_steps: int = 2000
    train_every_steps: int = 4

    max_grad_norm: float = 10.0


class RunningNorm:
    """
    Running mean/std normalizer for states.

    This computes mean and variance online (Welford-style) and produces:
      x_norm = (x - mean) / (std + 1e-7)
    """

    def __init__(self, dim: int, eps: float = 1e-7) -> None:
        self.dim = dim
        self.eps = eps
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)  # sum of squares of diffs

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def std(self) -> np.ndarray:
        if self.count < 2:
            return np.ones(self.dim, dtype=np.float64)
        var = self.m2 / (self.count - 1)
        return np.sqrt(np.maximum(var, 1e-12))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / (self.std() + self.eps)

    def state_dict(self) -> dict:
        return {
            "dim": self.dim,
            "eps": self.eps,
            "count": self.count,
            "mean": self.mean.tolist(),
            "m2": self.m2.tolist(),
        }

    @staticmethod
    def from_state_dict(d: dict) -> "RunningNorm":
        rn = RunningNorm(int(d["dim"]), float(d.get("eps", 1e-7)))
        rn.count = int(d["count"])
        rn.mean = np.array(d["mean"], dtype=np.float64)
        rn.m2 = np.array(d["m2"], dtype=np.float64)
        return rn


class ReplayBuffer:
    def __init__(self, maxlen: int) -> None:
        from collections import deque

        self.buf: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=maxlen)

    def __len__(self) -> int:
        return len(self.buf)

    def add(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: bool) -> None:
        self.buf.append((s.copy(), int(a), float(r), ns.copy(), bool(done)))

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import random

        batch = random.sample(self.buf, batch_size)
        states = np.stack([b[0] for b in batch])
        actions = np.array([b[1] for b in batch], dtype=np.int64)
        rewards = np.array([b[2] for b in batch], dtype=np.float32)
        next_states = np.stack([b[3] for b in batch])
        dones = np.array([b[4] for b in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, cfg: DQNConfig, device: torch.device) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.device = device

        self.q = QNetwork(state_dim, action_dim).to(device)
        self.q_target = QNetwork(state_dim, action_dim).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.loss_fn = nn.MSELoss()

        self.replay = ReplayBuffer(cfg.buffer_size)
        self.norm = RunningNorm(state_dim)

        self.global_step = 0

    def epsilon(self, episode_idx: int) -> float:
        # Linear decay across eps_decay_episodes
        frac = min(max(episode_idx / max(self.cfg.eps_decay_episodes, 1), 0.0), 1.0)
        return float(self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start))

    def act(self, obs: np.ndarray, eps: float, env_action_sample) -> int:
        # Update running stats and normalize
        self.norm.update(obs)
        obs_n = self.norm.normalize(obs).astype(np.float32)

        if np.random.random() < eps:
            return int(env_action_sample())

        with torch.no_grad():
            x = torch.as_tensor(obs_n, dtype=torch.float32, device=self.device).unsqueeze(0)
            qvals = self.q(x)
            return int(qvals.argmax(dim=1).item())

    def observe(self, s: np.ndarray, a: int, r: float, ns: np.ndarray, done: bool) -> None:
        # keep normalizer updated with next state too (helps coverage)
        self.norm.update(ns)
        self.replay.add(s, a, r, ns, done)

    def maybe_train(self) -> float | None:
        cfg = self.cfg
        self.global_step += 1

        if len(self.replay) < cfg.min_replay_size:
            return None
        if self.global_step % cfg.train_every_steps != 0:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(cfg.batch_size)

        # normalize with current running stats
        states_n = np.stack([self.norm.normalize(s) for s in states]).astype(np.float32)
        next_states_n = np.stack([self.norm.normalize(s) for s in next_states]).astype(np.float32)

        s = torch.as_tensor(states_n, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        ns = torch.as_tensor(next_states_n, dtype=torch.float32, device=self.device)
        d = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_q = self.q_target(ns).max(dim=1).values
            y = r + cfg.gamma * next_q * (1.0 - d)

        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(q_sa, y)

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), cfg.max_grad_norm)
        self.opt.step()

        if self.global_step % cfg.target_update_every_steps == 0:
            self.q_target.load_state_dict(self.q.state_dict())

        return float(loss.item())

    def state_dict(self) -> dict:
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "cfg": self.cfg.__dict__,
            "q_state_dict": self.q.state_dict(),
            "q_target_state_dict": self.q_target.state_dict(),
            "norm": self.norm.state_dict(),
            "global_step": self.global_step,
        }

    def load_state_dict(self, d: dict) -> None:
        self.q.load_state_dict(d["q_state_dict"])
        # target is optional on load, but we restore it for completeness
        if "q_target_state_dict" in d:
            self.q_target.load_state_dict(d["q_target_state_dict"])
        self.norm = RunningNorm.from_state_dict(d["norm"])
        self.global_step = int(d.get("global_step", 0))

