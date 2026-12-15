import argparse
import csv
import random
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from ..agents.model import DEVICE, PushDQN, save_model
from ..agents.pushes import scores
from ..game.board import Board
from ..game.environment import ACTIONS, SokobanEnv

DIFFICULTY_ORDER = {"easy": 0, "medium": 1, "hard": 2}
REPLAY_CAPACITY = 50_000
BATCH_SIZE = 64
WARMUP_STEPS = 128
UPDATE_INTERVAL = 4
TARGET_SYNC_INTERVAL = 400
DISCOUNT = 0.97
VISIT_PENALTY = 3
MAX_VISITS = 3
MOVE_COST = 0.03
TERMINAL_REWARD = 6


class EpisodeLog(NamedTuple):
    episode: int
    difficulty: str
    level: str
    solved: int
    pushes: int
    epsilon: float
    last_loss: float


@dataclass
class TrainingState:
    """
    Keep the networks, replay memory and update schedule across episodes.
    """

    model: PushDQN
    target: PushDQN
    optimizer: torch.optim.Optimizer
    replay: deque
    total_steps: int = 0
    examples: tuple | None = None


def expert_pushes(board, actions):
    """
    Match each BFS push to the network's choices, ignoring intermediate walks.
    """

    state = board.start
    player, boxes = state
    
    for action in actions:
    
        dr, dc = ACTIONS[action]
        player = player[0] + dr, player[1] + dc
        
        if player not in boxes:
            continue

        pushes, features = board.options(state)
        for index, push in enumerate(pushes):
            if push.state[0] == player and push.moves[-1] == action:
                yield features, index
                state = push.state
                _, boxes = state
                break
        else:
            raise ValueError(f"Unmatched BFS push at {player}")

    if boxes != board.goals:
        raise ValueError("Incomplete BFS demonstration")


def bfs_examples(groups, max_pushes):
    """
    Pack the demonstrated choices once and mask padding for variable action counts.
    """

    from ..agents.bfs import bfs_plan

    examples = []
    for difficulty, levels in groups.items():
        solved = 0
        for name, board in levels:
            plan = bfs_plan(board.env)
            if not plan:
                print(f"No BFS demonstration within the search budget for {name}")
                continue
            path = list(expert_pushes(board, plan))
            if len(path) <= max_pushes:
                examples.extend(path)
                solved += 1
        print(f"BFS demonstrations for {difficulty}: {solved}/{len(levels)}")

    if not examples:
        raise ValueError("No complete BFS demonstrations available for training")
    choices, labels = zip(*examples)
    batch = pad_sequence([torch.from_numpy(x) for x in choices], batch_first=True).to(DEVICE)
    lengths = torch.tensor([len(x) for x in choices], device=DEVICE)
    padding = torch.arange(batch.size(1), device=DEVICE)[None, :] >= lengths[:, None]
    return batch, padding, torch.tensor(labels, device=DEVICE)


def expert_loss(model, examples):
    """
    Encourage the demonstrated push to outrank other legal pushes by a margin.
    """

    batch, padding, labels = examples
    values = model(batch).masked_fill(padding, -torch.inf)
    expert = values.gather(1, labels[:, None])
    alternatives = values.scatter(1, labels[:, None], -torch.inf)
    return F.relu(alternatives.amax(dim=1) + 0.8 - expert.squeeze(1)).mean()


def load_boards(levels_dir):
    """
    Group playable boards by difficulty, starting with the easiest levels.
    """

    env = SokobanEnv(levels_dir=levels_dir)
    groups = {}
    for index, level in enumerate(env.levels):
        env.reset(index)
        board = Board(env)
        _, boxes = board.start
        if board.distance(boxes) == float("inf"):
            print(f"Skipping {level.name}: no valid crate-to-goal assignment")
            continue
        groups.setdefault(level.difficulty, []).append((level.name, board))

    if not groups:
        raise ValueError("No playable maps")

    tiers = sorted(groups, key=lambda tier: DIFFICULTY_ORDER.get(tier, 3))
    return {tier: groups[tier] for tier in tiers}


def choose_level(groups, episode, progress):
    """
    Rotate through unlocked difficulties and their levels using a zero-based episode.
    """

    tiers = list(groups)
    if progress < 0.15:
        tiers = tiers[:1]
    elif progress < 0.40:
        tiers = tiers[:2]

    round_index, tier_index = divmod(episode, len(tiers))
    difficulty = tiers[tier_index]
    levels = groups[difficulty]
    name, board = levels[round_index % len(levels)]
    return difficulty, name, board


def choose_push(model, pushes, features, visits, epsilon):
    """
    Penalize repeated positions during both exploration and exploitation.
    """

    values = scores(model, features)
    if random.random() < epsilon:
        values = [random.random() for _ in pushes]

    def adjusted_score(index):
        next_state = pushes[index].state
        return values[index] - VISIT_PENALTY * visits[next_state]

    return max(range(len(pushes)), key=adjusted_score)


def push_reward(board, boxes, push, won, next_features):
    """
    Reward progress toward the goals and penalize long walks and dead ends.
    """

    progress = board.distance(boxes) - push.distance
    reward = progress - MOVE_COST * len(push.moves)
    if won:
        return reward + TERMINAL_REWARD
    if len(next_features) == 0:
        return reward - TERMINAL_REWARD
    return reward


@torch.no_grad()
def double_dqn_targets(model, target, rewards, successors):
    """
    Select the next push with the online network and evaluate it with the target network.
    """

    expected = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
    lengths = torch.tensor([len(options) for options in successors], device=DEVICE)
    options = [torch.from_numpy(features) for features in successors]
    batch = pad_sequence(options, batch_first=True).to(DEVICE)
    if batch.size(1) == 0:
        return expected

    # Each board offers a different number of pushes. Exclude padding from the choice.
    indices = torch.arange(batch.size(1), device=DEVICE)
    padding = indices[None, :] >= lengths[:, None]
    values = model(batch).masked_fill(padding, -torch.inf)
    best_actions = values.argmax(dim=1, keepdim=True)

    future = target(batch).gather(1, best_actions).squeeze(1)
    return expected + DISCOUNT * future.masked_fill(lengths == 0, 0)


def update(model, target, optimizer, replay, examples=None):
    """
    Update the online network from one random batch of past pushes.
    """

    batch = random.sample(replay, BATCH_SIZE)
    features, rewards, successors = zip(*batch)
    current = model(torch.as_tensor(np.stack(features), device=DEVICE))
    expected = double_dqn_targets(model, target, rewards, successors)
    loss = F.smooth_l1_loss(current, expected)
    if examples is not None:
        loss = loss + expert_loss(model, examples)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    optimizer.step()
    return loss.item()


def run_episode(training, board, max_pushes, epsilon):
    """
    Play one board and schedule network updates using the global push count.
    """

    state = board.start
    visits = Counter([state])
    trajectory = []
    last_loss = 0.0

    for _ in range(max_pushes):
        pushes, features = board.options(state)
        if not pushes:
            break

        index = choose_push(training.model, pushes, features, visits, epsilon)
        push = pushes[index]
        _, boxes = state
        _, next_boxes = push.state
        won = next_boxes == board.goals
        next_features = features[:0] if won else board.options(push.state)[1]
        reward = push_reward(board, boxes, push, won, next_features)

        transition = features[index], reward, next_features
        training.replay.append(transition)
        trajectory.append(transition)
        state = push.state
        visits[state] += 1
        training.total_steps += 1

        if training.total_steps % UPDATE_INTERVAL == 0 and len(training.replay) >= WARMUP_STEPS:
            last_loss = update(
                training.model, training.target, training.optimizer, training.replay, training.examples
            )
            
        if training.total_steps % TARGET_SYNC_INTERVAL == 0:
            training.target.load_state_dict(training.model.state_dict())

        if won:
            # Give successful trajectories a second chance to be sampled.
            training.replay.extend(trajectory)
            break
        if visits[state] > MAX_VISITS:
            break

    return state[1] == board.goals, len(trajectory), last_loss


def save_results(model, rows, args):
    """
    Write the checkpoint and one CSV row per episode.
    """

    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, args.model)
    with args.log.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(EpisodeLog._fields)
        writer.writerows(rows)


def train(args):
    """
    Train the push network with progressively harder levels.
    """

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    groups = load_boards(args.levels_dir)
    counts = ", ".join(f"{tier}={len(levels)}" for tier, levels in groups.items())
    print(f"Training levels by difficulty: {counts}")

    model = PushDQN().to(DEVICE)
    training = TrainingState(
        model=model,
        target=deepcopy(model).eval(),
        optimizer=torch.optim.Adam(model.parameters(), lr=0.001),
        replay=deque(maxlen=REPLAY_CAPACITY),
    )
    
    if args.bfs_demo:
        training.examples = bfs_examples(groups, args.pushes)
        for _ in range(200):
            training.optimizer.zero_grad(set_to_none=True)
            loss = expert_loss(model, training.examples)
            loss.backward()
            training.optimizer.step()
    
        training.target.load_state_dict(model.state_dict())
    
    rows = []
    solved_levels = set()

    for episode in range(args.episodes):
        progress = episode / args.episodes
        difficulty, name, board = choose_level(groups, episode, progress)
        epsilon = max(0.08, 0.9 - progress)

        solved, pushes, loss = run_episode(training, board, args.pushes, epsilon)
        if solved:
            solved_levels.add(name)

        number = episode + 1
        rows.append(EpisodeLog(number, difficulty, name, int(solved), pushes, epsilon, loss))
        if number % 100 == 0:
            wins = sum(row.solved for row in rows[-100:])
            print(
                f"Episode {number}/{args.episodes} - Wins in the last 100 episodes: {wins} "
                f"- Levels solved: {len(solved_levels)}"
            )

    save_results(model, rows, args)
    print(f"Model saved to {args.model}")
    print(f"Training log saved to {args.log}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels-dir", type=Path, default=Path("data/training"))
    parser.add_argument("--bfs-demo", action="store_true", help="Learn from BFS pushes during training")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--pushes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    
    suffix = "push_bfs" if args.bfs_demo else "push"
    args.model = args.model or Path(f"models/dqn_{suffix}.pt")
    args.log = args.log or Path(f"results/training_{suffix}.csv")
    
    if not args.levels_dir.exists() or min(args.episodes, args.pushes) < 1:
        parser.error("Provide valid levels and positive episode and push counts")
        
    train(args)
