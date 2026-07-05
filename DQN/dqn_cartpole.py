import argparse
import csv
import math
import random
from collections import deque, namedtuple
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


Transition = namedtuple("Transition", ("state", "action", "reward", "next_state", "done"))


class CartPoleEnv:
    """A small, self-contained CartPole environment with Gym-like dynamics."""

    def __init__(self, seed=0):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 2.4
        self.max_steps = 500
        self.rng = np.random.default_rng(seed)
        self.state = None
        self.steps = 0

    def reset(self):
        self.state = self.rng.uniform(low=-0.05, high=0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action):
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        costheta = math.cos(theta)
        sintheta = math.sin(theta)

        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta**2 / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1

        done = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
            or self.steps >= self.max_steps
        )
        reward = 1.0
        return self.state.copy(), reward, done


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        return Transition(*zip(*transitions))

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, state_dim, action_dim, args, device):
        self.action_dim = action_dim
        self.gamma = args.gamma
        self.batch_size = args.batch_size
        self.device = device
        self.policy_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net = QNetwork(state_dim, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=args.lr)
        self.memory = ReplayBuffer(args.buffer_size)

    def select_action(self, state, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.policy_net(state_tensor).argmax(dim=1).item())

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = self.memory.sample(self.batch_size)
        states = torch.tensor(np.array(batch.state), dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch.action, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards = torch.tensor(batch.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.array(batch.next_state), dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.policy_net(states).gather(1, actions)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            targets = rewards + self.gamma * (1.0 - dones) * next_q_values

        loss = nn.functional.smooth_l1_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        return float(loss.item())

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())


def moving_average(values, window=20):
    if not values:
        return []
    result = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        result.append(float(np.mean(values[start : idx + 1])))
    return result


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = CartPoleEnv(seed=args.seed)
    agent = DQNAgent(state_dim=4, action_dim=2, args=args, device=device)
    rewards = []
    losses = []

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        episode_losses = []
        epsilon = args.eps_end + (args.eps_start - args.eps_end) * math.exp(
            -episode / args.eps_decay
        )

        for _ in range(args.max_steps):
            action = agent.select_action(state, epsilon)
            next_state, reward, done = env.step(action)
            agent.memory.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            loss = agent.optimize()
            if loss is not None:
                episode_losses.append(loss)
            if done:
                break

        if episode % args.target_update == 0:
            agent.update_target()

        rewards.append(episode_reward)
        losses.append(float(np.mean(episode_losses)) if episode_losses else 0.0)
        avg_reward = np.mean(rewards[-20:])
        print(
            f"Episode {episode:03d} | reward={episode_reward:6.1f} "
            f"| avg20={avg_reward:6.1f} | epsilon={epsilon:.3f}",
            flush=True,
        )

    torch.save(agent.policy_net.state_dict(), output_dir / "dqn_cartpole_model.pt")
    save_metrics(output_dir / "training_metrics.csv", rewards, losses)
    save_plot(output_dir / "training_curve.png", rewards)
    return rewards


def save_metrics(path, rewards, losses):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "loss"])
        for episode, (reward, loss) in enumerate(zip(rewards, losses), start=1):
            writer.writerow([episode, reward, loss])


def save_plot(path, rewards):
    episodes = np.arange(1, len(rewards) + 1)
    plt.figure(figsize=(8, 4.5), dpi=160)
    plt.plot(episodes, rewards, color="#1f77b4", linewidth=1.2, label="Episode reward")
    plt.plot(
        episodes,
        moving_average(rewards, window=20),
        color="#d62728",
        linewidth=2.0,
        label="20-episode moving average",
    )
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training on CartPole")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    env = CartPoleEnv(seed=args.seed + 100)
    net = QNetwork(4, 2).to(device)
    net.load_state_dict(torch.load(args.model_path, map_location=device))
    net.eval()
    scores = []

    for episode in range(1, args.eval_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        for _ in range(args.max_steps):
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                action = int(net(state_tensor).argmax(dim=1).item())
            state, reward, done = env.step(action)
            total_reward += reward
            if done:
                break
        scores.append(total_reward)
        print(f"Eval episode {episode:02d} | reward={total_reward:.1f}")

    print(f"Average eval reward: {np.mean(scores):.1f}")


def parse_args():
    parser = argparse.ArgumentParser(description="DQN implementation for CartPole.")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-size", type=int, default=50000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay", type=float, default=80.0)
    parser.add_argument("--target-update", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--model-path", type=str, default="results/dqn_cartpole_model.pt")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)
