from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

from .level_loader import SokobanLevel, load_levels

ACTIONS = {
    0: (-1, 0),  # up
    1: (1, 0),   # down
    2: (0, -1),  # left
    3: (0, 1),   # right
}

GAMMA = 0.99

@dataclass
class StepInfo:
    moved: bool = False
    pushed: bool = False
    solved: bool = False
    deadlock: bool = False
    invalid: bool = False


class SokobanEnv:
    num_actions = 4

    def __init__(
        self,
        max_steps: int = 80,
        shaping_scale: float = 0.15,
        levels_dir: str | Path | None = None,
    ):
        self.max_steps = max_steps
        self.shaping_scale = shaping_scale
        self.levels_dir = str(levels_dir) if levels_dir is not None else None

        loaded: list[SokobanLevel] = []
        if levels_dir is not None and Path(levels_dir).exists():
            loaded = load_levels(levels_dir)
        self.levels = loaded
        self._reachable = {}

        self.level_index = 0
        self.level_name = ""
        self.walls: set[tuple[int, int]] = set()
        self.player = (0, 0)
        self.boxes: set[tuple[int, int]] = set()
        self.goals: set[tuple[int, int]] = set()
        self.steps = 0
        self.done = False
        self.last_info = StepInfo()
        self.reset(0)

    @property
    def box(self) -> tuple[int, int]:
        return min(self.boxes) if self.boxes else (-1, -1)

    @property
    def goal(self) -> tuple[int, int]:
        return min(self.goals) if self.goals else (-1, -1)

    def reset(self, level_idx: Optional[int] = None) -> np.ndarray:
        if level_idx is None:
            level_idx = int(np.random.randint(len(self.levels)))
        self.level_index = int(level_idx) % len(self.levels)
        level = self.levels[self.level_index]
        self.level_name = level.name
        self.player = level.player
        self.boxes = set(level.boxes)
        self.goals = set(level.goals)
        self.walls = set(level.walls)

        # The loader already marks missing cells in irregular rows as walls.
        self.height, self.width = level.height, level.width
        self.obs_shape = (4, self.height, self.width)

        self.steps = 0
        self.done = False
        self.last_info = StepInfo()
        return self.get_obs()

    def is_wall(self, cell):
        r, c = cell
        return not (0 <= r < self.height and 0 <= c < self.width) or cell in self.walls

    def box_can_reach_goal(self, box):
        # Reverse pushes ignoring other boxes. Both the previous box position
        # and the player's supporting square must be free of walls.
        if self.level_index not in self._reachable:
            reachable = set(self.goals)
            pending = list(self.goals)
            while pending:
                r, c = pending.pop()
                for dr, dc in ACTIONS.values():
                    prev = (r - dr, c - dc)
                    support = (r - 2 * dr, c - 2 * dc)
                    if prev not in reachable and not self.is_wall(prev) and not self.is_wall(support):
                        reachable.add(prev)
                        pending.append(prev)
            self._reachable[self.level_index] = reachable
        return box in self._reachable[self.level_index]

    def get_obs(self) -> np.ndarray:
        obs = np.zeros(self.obs_shape, dtype=np.uint8)
        for r, c in self.walls:
            obs[0, r, c] = 1.0
        obs[1, self.player[0], self.player[1]] = 1.0
        for r, c in self.boxes:
            obs[2, r, c] = 1.0
        for r, c in self.goals:
            obs[3, r, c] = 1.0
        return obs

    @staticmethod
    def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _goal_assignment_distance(self) -> float:
        """
        Greedy box-goal matching used as a light reward-shaping potential.
        """

        if not self.boxes or not self.goals:
            return 0.0

        pairs = sorted(
            (self.manhattan(box, goal), box, goal)
            for box in self.boxes for goal in self.goals
        )

        used_boxes: set[tuple[int, int]] = set()
        used_goals: set[tuple[int, int]] = set()
        total = 0.0

        for distance, box, goal in pairs:
            if box not in used_boxes and goal not in used_goals:
                total += distance
                used_boxes.add(box)
                used_goals.add(goal)
                if len(used_boxes) == min(len(self.boxes), len(self.goals)):
                    break

        return total


    def _potential(self) -> float:
        if self.is_solved():
            return 0.0

        matching_distance = self._goal_assignment_distance()
        player_box_distance = min(
            (self.manhattan(self.player, box) for box in self.boxes),
            default=0,
        )

        return -matching_distance - 0.2 * player_box_distance


    def is_solved(self) -> bool:
        return self.boxes == self.goals


    def valid_actions(self) -> list[int]:
        """
        Actions that move the player or boxes without crossing obstacles.
        """

        actions = []
        for action, (dr, dc) in ACTIONS.items():
            nr, nc = self.player[0] + dr, self.player[1] + dc
            nxt = (nr, nc)
            if self.is_wall(nxt):
                continue
            if nxt in self.boxes:
                box_next = (nr + dr, nc + dc)
                if self.is_wall(box_next) or box_next in self.boxes:
                    continue
            actions.append(action)
        return actions

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.done:
            return self.get_obs(), 0.0, True, {"already_done": True}
        if action not in ACTIONS:
            raise ValueError(f"Action must be 0, 1, 2 or 3, got {action}")

        old_potential = self._potential()
        dr, dc = ACTIONS[action]
        old_player, old_boxes = self.player, set(self.boxes)
        nr, nc = self.player[0] + dr, self.player[1] + dc
        nxt = (nr, nc)
        info = StepInfo()
        reward = -0.02

        if self.is_wall(nxt):
            info.invalid = True
            reward -= 0.18
        elif nxt in self.boxes:
            box_next = (nr + dr, nc + dc)
            if self.is_wall(box_next) or box_next in self.boxes:
                info.invalid = True
                reward -= 0.18
            else:
                self.player = nxt
                self.boxes.remove(nxt)
                self.boxes.add(box_next)
                info.moved = True
                info.pushed = True
        else:
            self.player = nxt
            info.moved = True

        self.steps += 1
        info.solved = self.is_solved()
        info.deadlock = any(not self.box_can_reach_goal(box) for box in self.boxes)

        if info.solved:
            reward += 10.0
            self.done = True
        elif info.deadlock:
            reward -= 3.0
            self.done = True
        elif self.steps >= self.max_steps:
            reward -= 2.0
            self.done = True

        if self.shaping_scale:
            new_potential = 0.0 if self.done else self._potential()
            reward += self.shaping_scale * (GAMMA * new_potential - old_potential)

        self.last_info = info
        info_dict = {
            "moved": info.moved,
            "pushed": info.pushed,
            "solved": info.solved,
            "deadlock": info.deadlock,
            "invalid": info.invalid,
            "steps": self.steps,
            "level": self.level_index,
            "level_name": self.level_name,
            "old_player": old_player,
            "old_boxes": old_boxes,
            "old_box": min(old_boxes) if old_boxes else (-1, -1),
        }

        return self.get_obs(), float(reward), self.done, info_dict
