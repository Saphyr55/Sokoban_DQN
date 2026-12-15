from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from ..agents.model import DEVICE, DQN, save_model, select_action
from ..game.environment import ACTIONS, GAMMA, SokobanEnv

MAX_BATCH_CELLS = 65_536
REPLAY_BYTES = 512 * 1024**2
TARGET_UPDATE_INTERVAL = 500
IMITATION_UPDATES = 500


class EpisodeLog(NamedTuple):
    episode: int
    episode_return: float
    solved: int
    steps: int
    epsilon: float
    mean_loss: float
    success_rate_100: float
    mean_return_100: float


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: float
    next_valid_actions: list[int]


class ReplayBuffer:
    def __init__(self, capacity: int = 300_000):
        self.data = deque(maxlen=capacity)

    def add(self, *args):
        self.data.append(Transition(*args))

    def sample(self, batch_size: int):
        return random.sample(self.data, batch_size)

    def __len__(self):
        return len(self.data)


def demonstrations(env):
    """
    Collect successful examples only from the training maps.
    """

    from ..agents.bfs import bfs_plan

    examples = []
    for i in range(len(env.levels)):
        obs = env.reset(i)
        plan = bfs_plan(env)
        if not plan or len(plan) > env.max_steps:
            continue
        for action in plan:
            examples.append((obs, action))
            obs, _, _, _ = env.step(action)
    if not examples:
        raise ValueError("No training level solved within --max-steps")
    return ExamplePool(examples)


def group_states(states):
    """
    Batch equal shapes together, retaining indices into the original sample.
    """

    groups = {}
    for i, state in enumerate(states):
        groups.setdefault(state.shape, []).append(i)

    batches = []
    for indices in groups.values():
        observations = np.stack([states[i] for i in indices])
        batches.append((indices, torch.as_tensor(observations, device=DEVICE)))
    return batches


def batch_q(model, groups):
    """
    Restore the original sample order after evaluating each grid size.
    """

    if len(groups) == 1:
        return model(groups[0][1])

    order = [i for indices, _ in groups for i in indices]
    values = torch.cat([model(states) for _, states in groups])

    original_order = torch.as_tensor(np.argsort(order), device=DEVICE)
    return values[original_order]


class ExamplePool:
    """
    Keep long paths on the CPU and bound convolution memory per update.
    """

    def __init__(self, examples):
        self.examples = examples
        area = max(state.shape[1] * state.shape[2] for state, _ in examples)
        self.limit = max(1, MAX_BATCH_CELLS // area)
        self.full_batch = self.pack(examples) if len(examples) <= self.limit else None

    @staticmethod
    def pack(examples):
        states, actions = zip(*examples)
        return group_states(states), torch.as_tensor(actions, device=DEVICE)

    def sample(self):
        if self.full_batch is not None:
            return self.full_batch

        return self.pack(random.sample(self.examples, self.limit))


def explore(env, visits, valid):
    """
    Prefer rarely visited successors during exploration, without planning.
    """

    choices = []
    for action in valid:
        dr, dc = ACTIONS[action]
        player = env.player[0] + dr, env.player[1] + dc
        boxes = env.boxes

        if player in boxes:
            dest = player[0] + dr, player[1] + dc
            if not env.box_can_reach_goal(dest):
                continue

            boxes = boxes - {player} | {dest}

        key = (player, frozenset(boxes))
        choices.append((visits.get(key, 0), random.random(), action))

    return min(choices)[2] if choices else random.choice(valid or list(ACTIONS))


def erase_loops(trajectory):
    """
    Keep the last departure from each recurrent state on a winning run.
    """

    last = {obs.tobytes(): i for i, (obs, _) in enumerate(trajectory)}
    path = []
    i = 0

    while i < len(trajectory):
        i = last[trajectory[i][0].tobytes()]
        path.append(trajectory[i])
        i += 1

    return path


def fit_examples(online, optimizer, examples, updates):
    """
    Fit successful actions until the full batch satisfies the margin or the update limit is reached.
    """

    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        loss = imitation_loss(online, examples)

        if examples.full_batch is not None and loss.item() == 0:
            break

        loss.backward()
        optimizer.step()


def imitation_loss(online, examples):
    states, actions = examples.sample()
    # Encourage a margin while leaving the absolute Q values to the TD loss.
    return F.multi_margin_loss(batch_q(online, states), actions, margin=0.8)


@torch.no_grad()
def double_dqn_targets(online, target, batch, gamma):
    """
    Choose legal actions with the online network and score them with the target network.
    """

    next_states = group_states([step.next_state for step in batch])
    online_q = batch_q(online, next_states)
    actions = range(online_q.shape[1])
    legal = torch.as_tensor(
        [[action in step.next_valid_actions for action in actions] for step in batch],
        dtype=torch.bool,
        device=DEVICE,
    )
    masked_q = online_q.masked_fill(~legal, -torch.inf)
    best_actions = masked_q.argmax(dim=1, keepdim=True)
    next_q = batch_q(target, next_states).gather(1, best_actions)
    next_q.masked_fill_(~legal.any(dim=1, keepdim=True), 0.0)

    rewards = torch.tensor([step.reward for step in batch], dtype=torch.float32, device=DEVICE)
    dones = torch.tensor([step.done for step in batch], dtype=torch.float32, device=DEVICE)
    return rewards[:, None] + gamma * (1.0 - dones[:, None]) * next_q


def optimize(online, target, optimizer, memory, batch_size, gamma, examples=None):
    """
    Apply one replay update, optionally reinforcing actions from successful runs.
    """

    batch = memory.sample(batch_size)
    states = group_states([step.state for step in batch])
    actions = torch.tensor([step.action for step in batch], dtype=torch.int64, device=DEVICE)
    current_q = batch_q(online, states).gather(1, actions[:, None])
    target_q = double_dqn_targets(online, target, batch, gamma)

    loss = F.smooth_l1_loss(current_q, target_q)
    if examples is not None:
        loss = loss + imitation_loss(online, examples)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
    optimizer.step()

    return float(loss.item())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--levels-dir", type=str, default="data/training",
                        help="Root folder containing .txt levels")
    parser.add_argument("--max-steps", type=int, default=80, help="Maximum player actions per episode")
    parser.add_argument("--bfs-demo", action="store_true",
                        help="Guide training with BFS solutions on small training maps")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--shaping", type=float, default=0.5,
                        help="Potential-based reward shaping scale; set 0 for the ablation experiment")
    parser.add_argument("--model", type=str)
    parser.add_argument("--log", type=str)
    args = parser.parse_args()
    
    if args.episodes < 1 or args.max_steps < 1:
        parser.error("--episodes and --max-steps must be positive")
        
    mode = "demo" if args.bfs_demo else "autonomous"
    args.model = args.model or f"models/dqn_{mode}.pt"
    args.log = args.log or f"results/training_{mode}.csv"

    if not Path(args.levels_dir).exists():
        parser.error(f"Missing levels: {args.levels_dir}")
        
    return args


def replay_settings(levels):
    """
    Bound memory use by the largest map, with two four-channel uint8 states per step.
    """

    area = max(level.height * level.width for level in levels)
    capacity = max(1, min(50_000, REPLAY_BYTES // (8 * area)))
    batch_size = max(1, min(64, MAX_BATCH_CELLS // area))
    warmup = min(250, capacity)
    
    return ReplayBuffer(capacity), batch_size, max(batch_size, warmup)


def choose_level(episode, level_count, best_paths, bfs_demo):
    """
    Give unsolved maps an extra attempt every other episode during self-imitation.
    """

    if bfs_demo or episode % 2 == 0:
        return None

    unsolved = [index for index in range(level_count) if index not in best_paths]
    return random.choice(unsolved) if unsolved else None


def train(env, args):
    """
    Train the CNN using BFS examples or the agent's own shortest successful paths.
    """

    online = DQN().to(DEVICE)
    optimizer = optim.Adam(online.parameters(), lr=0.0001 if args.bfs_demo else 0.0005)
    best_paths = {}
    
    examples = demonstrations(env) if args.bfs_demo else None
    if examples is not None:
        fit_examples(online, optimizer, examples, IMITATION_UPDATES)
        
    target = DQN().to(DEVICE)
    target.load_state_dict(online.state_dict())
    target.eval()

    memory, batch_size, warmup = replay_settings(env.levels)
    update_every = 4 if args.bfs_demo else 8
    epsilon_decay = max(5000, args.episodes * 12.0)
    total_steps = 0

    rows = []
    recent_success = deque(maxlen=100)
    recent_return = deque(maxlen=100)
    losses = deque(maxlen=100)

    for episode in range(1, args.episodes + 1):
        level = choose_level(episode, len(env.levels), best_paths, args.bfs_demo)
        obs = env.reset(level)
        progress = (episode - 1) / args.episodes
        epsilon = 1.0 if level is not None else max(0.05, 1.0 - 1.2 * progress)
        trajectory = []
        visits = Counter([(env.player, frozenset(env.boxes))])

        episode_return = 0.0
        solved = False

        for _ in range(env.max_steps):
            valid = env.valid_actions()

            if args.bfs_demo:
                epsilon = 0.1 + 0.9 * np.exp(-total_steps / epsilon_decay)
                action = select_action(online, obs, float(epsilon), valid)
            else:
                if random.random() < epsilon:
                    action = explore(env, visits, valid)
                else:
                    action = select_action(online, obs, 0.0, valid)
                    
                trajectory.append((obs, action))

            next_obs, reward, done, info = env.step(action)
            if not args.bfs_demo:
                visits[env.player, frozenset(env.boxes)] += 1

            next_valid = [] if done else env.valid_actions()
            memory.add(obs, action, reward, next_obs, float(done), next_valid)

            obs = next_obs
            episode_return += reward
            total_steps += 1

            solved = bool(info["solved"])

            if len(memory) >= warmup and total_steps % update_every == 0:
                loss = optimize(online, target, optimizer, memory, batch_size, GAMMA, examples)
                losses.append(loss)

            if total_steps % TARGET_UPDATE_INTERVAL == 0:
                target.load_state_dict(online.state_dict())

            if done:
                break

        if solved and not args.bfs_demo:
            path = erase_loops(trajectory)
            previous = best_paths.get(env.level_index)
            
            if previous is None or len(path) < len(previous):
                best_paths[env.level_index] = path
                examples = ExamplePool([step for run in best_paths.values() for step in run])

        recent_success.append(float(solved))
        recent_return.append(episode_return)
        avg_loss = float(np.mean(losses)) if losses else 0.0
        success_rate = float(np.mean(recent_success))
        mean_return = float(np.mean(recent_return))
        
        rows.append(EpisodeLog(
            episode, episode_return, int(solved), env.steps,
            epsilon, avg_loss, success_rate, mean_return,
        ))

        if episode == 1 or episode % 10 == 0:
            print(
                f"Episode {episode:5d}/{args.episodes},  "
                f"Success={success_rate:.4f}/1.0, "
                f"Return={mean_return:.4f}, "
                f"Epsilon={epsilon:.4f}, "
                f"Loss={avg_loss:.4f}"
            )

    if not args.bfs_demo and examples is not None:
        # Consolidate only actions observed in the agent's own successful episodes.
        fit_examples(online, optimizer, examples, IMITATION_UPDATES)
        print(f"Levels solved during exploration: {len(best_paths)}/{len(env.levels)}")

    return online, rows


def save_results(model, rows, args):
    """
    Write the checkpoint and the episode history consumed by the plotting script.
    """

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    save_model(model, args.model)

    with open(args.log, "w", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["episode", "return", *EpisodeLog._fields[2:]])
        writer.writerows(rows)

    print(f"\nModel saved to {args.model}")
    print(f"Training log saved to {args.log}")
    window = min(len(rows), 100)
    print(f"Training success with exploration ({window} episodes): {rows[-1].success_rate_100:.1%}")


def main():
    args = parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    if DEVICE.type == "cpu":
        torch.set_num_threads(1)

    env = SokobanEnv(
        max_steps=args.max_steps,
        shaping_scale=args.shaping,
        levels_dir=args.levels_dir,
    )

    print(f"Loaded {len(env.levels)} levels at native resolution")
    for i, level in enumerate(env.levels):
        print(f"  [{i}]: {level.name} ({level.height}x{level.width})")

    model, rows = train(env, args)
    save_results(model, rows, args)
