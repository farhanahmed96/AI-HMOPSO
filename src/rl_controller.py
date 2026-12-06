"""
RL Controller — Real-time PSO Parameter Tuner
Uses Deep Q-Network to dynamically adjust inertia weight,
cognitive coefficient, and social coefficient every iteration.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random


# ── DQN Network ──────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    """Small Q-network: 4 state features → 27 discrete actions."""

    def __init__(self, state_dim=4, action_dim=27):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# ── Action Space ─────────────────────────────────────────────────────────────

# Discrete combinations of (w, c1, c2)
W_OPTIONS  = [0.4, 0.7, 0.9]          # inertia weight
C1_OPTIONS = [1.0, 1.5, 2.0]          # cognitive coefficient
C2_OPTIONS = [1.0, 1.5, 2.0]          # social coefficient

ACTIONS = [
    (w, c1, c2)
    for w  in W_OPTIONS
    for c1 in C1_OPTIONS
    for c2 in C2_OPTIONS
]  # 27 actions total


# ── RL Controller ─────────────────────────────────────────────────────────────

class RLController:
    """
    Deep Q-Network controller that observes swarm state every iteration
    and outputs the best (w, c1, c2) parameter set.

    State  = [convergence_rate, diversity, archive_quality, iteration_ratio]
    Action = one of 27 (w, c1, c2) combinations
    Reward = improvement in hypervolume indicator
    """

    def __init__(self,
                 state_dim=4,
                 gamma=0.95,
                 epsilon=1.0,
                 epsilon_min=0.05,
                 epsilon_decay=0.995,
                 lr=1e-3,
                 batch_size=32,
                 memory_size=2000):

        self.action_dim   = len(ACTIONS)
        self.gamma        = gamma
        self.epsilon      = epsilon
        self.epsilon_min  = epsilon_min
        self.epsilon_decay= epsilon_decay
        self.batch_size   = batch_size

        self.memory = deque(maxlen=memory_size)

        self.device = torch.device("cpu")  # keep lightweight

        self.q_net      = QNetwork(state_dim, self.action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer  = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn    = nn.MSELoss()

        self._step_count = 0
        self._prev_hv    = 0.0

    # ── Public API ────────────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray) -> tuple:
        """Epsilon-greedy action selection. Returns (w, c1, c2)."""
        if random.random() < self.epsilon:
            idx = random.randint(0, self.action_dim - 1)
        else:
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                idx = int(self.q_net(s).argmax(dim=1).item())
        return ACTIONS[idx], idx

    def build_state(self,
                    swarm_positions: np.ndarray,
                    archive_objs: np.ndarray,
                    iteration: int,
                    max_iter: int,
                    prev_hv: float,
                    curr_hv: float) -> np.ndarray:
        """
        Construct 4-element state vector from swarm statistics.
        All values normalised to [0, 1].
        """
        # 1. Convergence rate — how much HV improved last step (clipped)
        convergence = np.clip((curr_hv - prev_hv) / (abs(prev_hv) + 1e-8), -1, 1) * 0.5 + 0.5

        # 2. Diversity — mean pairwise distance in decision space (normalised)
        if len(swarm_positions) > 1:
            diffs  = swarm_positions[:, None, :] - swarm_positions[None, :, :]
            dists  = np.sqrt((diffs ** 2).sum(axis=-1))
            div    = np.clip(dists.mean() / (dists.max() + 1e-8), 0, 1)
        else:
            div = 0.5

        # 3. Archive quality — size of archive relative to expected max (100)
        arch_quality = np.clip(len(archive_objs) / 100.0, 0, 1)

        # 4. Progress — how far along the run we are
        progress = iteration / max(max_iter, 1)

        return np.array([convergence, div, arch_quality, progress], dtype=np.float32)

    def store(self, state, action_idx, reward, next_state, done):
        self.memory.append((state, action_idx, reward, next_state, float(done)))

    def compute_reward(self, prev_hv: float, curr_hv: float,
                       diversity: float, stagnated: bool) -> float:
        """
        Reward = HV improvement + diversity bonus − stagnation penalty.
        """
        hv_improvement = (curr_hv - prev_hv) / (abs(prev_hv) + 1e-8)
        reward = hv_improvement * 10.0 + diversity * 0.5
        if stagnated:
            reward -= 1.0
        return float(np.clip(reward, -5, 5))

    def learn(self):
        """Train Q-network on a random mini-batch from replay memory."""
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        S  = torch.FloatTensor(np.array(states)).to(self.device)
        A  = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        R  = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        S2 = torch.FloatTensor(np.array(next_states)).to(self.device)
        D  = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        q_vals      = self.q_net(S).gather(1, A)
        with torch.no_grad():
            max_q_next  = self.target_net(S2).max(dim=1, keepdim=True)[0]
            target      = R + self.gamma * max_q_next * (1 - D)

        loss = self.loss_fn(q_vals, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Sync target network every 10 steps
        self._step_count += 1
        if self._step_count % 10 == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def save(self, path: str):
        torch.save(self.q_net.state_dict(), path)

    def load(self, path: str):
        self.q_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.epsilon = self.epsilon_min  # no exploration after loading
