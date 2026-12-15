from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch

from ..game.environment import SokobanEnv
from ..agents.policy import action_source
from ..agents.model import load_model


def run_episode(env, policy, level_idx):
    env.reset(level_idx)
    get_move = action_source(policy, env)
    total_reward = 0.0
    while not env.done:
        action = get_move()
        if action is None:
            break
        _, reward, _, _ = env.step(action)
        total_reward += reward
    return {"solved": int(env.is_solved()), "steps": env.steps, "return": total_reward}


def summarize(name, rows):
    return {
        "agent": name,
        "success_rate": float(np.mean([r["solved"] for r in rows])) if rows else float("nan"),
        "mean_steps_all": float(np.mean([r["steps"] for r in rows])) if rows else float("nan"),
        "mean_steps_success": float(np.mean([r["steps"] for r in rows if r["solved"]])) if any(r["solved"] for r in rows) else float("nan"),
        "mean_return": float(np.mean([r["return"] for r in rows])) if rows else float("nan"),
        "episodes": len(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/dqn_push.pt")
    parser.add_argument("--dqn-only", action="store_true", help="Evaluate only the autonomous DQN")
    parser.add_argument("--bfs-model", default="models/dqn_push_bfs.pt")
    parser.add_argument("--details", help="CSV with results for each level and episode")
    parser.add_argument(
        "--episodes-per-level",
        type=int,
        default=1,
        help="Episodes per level (one is enough for a deterministic DQN)",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--levels-dir",
        default="data/non_training",
        help="Root folder for .txt levels (searched recursively)",
    )
    parser.add_argument("--csv", default="results/evaluation.csv")
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not Path(args.levels_dir).exists():
        parser.error(f"Missing levels: {args.levels_dir}")
    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    env = SokobanEnv(
        max_steps=args.max_steps,
        shaping_scale=0.0,
        levels_dir=args.levels_dir,
    )

    print(f"Levels to evaluate: {len(env.levels)}")
    for level in env.levels:
        print(f"  - {level.name} ({level.height}x{level.width})")

    agents = [("Autonomous DQN", load_model(args.model))]
    if not args.dqn_only:
        agents.extend([("DQN + BFS", load_model(args.bfs_model)), ("BFS", None)])
    results = []
    details = []
    for name, policy in agents:
        episode_rows = []
        for level_idx in range(len(env.levels)):
            for episode in range(max(1, args.episodes_per_level)):
                row = run_episode(env, policy, level_idx)
                episode_rows.append(row)
                difficulty = env.levels[level_idx].difficulty
                details.append(dict(agent=name, difficulty=difficulty, level=env.level_name, episode=episode + 1, **row))
        summary = summarize(name, episode_rows)
        results.append(summary)
        print(
            f"{name:14s} - success rate={summary['success_rate']:.1%} - "
            f"mean moves={summary['mean_steps_all']:.1f} - "
            f"mean moves on success={summary['mean_steps_success']:.1f} - "
            f"mean return={summary['mean_return']:.2f}"
        )
        for difficulty in sorted({level.difficulty for level in env.levels}):
            subset = [r for r in details if r["agent"] == name and r["difficulty"] == difficulty]
            print(f"  {difficulty} {sum(r['solved'] for r in subset)}/{len(subset)}")

    if args.details:
        Path(args.details).parent.mkdir(parents=True, exist_ok=True)
        with open(args.details, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
    os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved to {args.csv}")
