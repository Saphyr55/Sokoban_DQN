from collections import deque
from copy import copy
from functools import lru_cache
from math import inf
from typing import NamedTuple

import numpy as np

from .deadlocks import frozen_block
from .environment import ACTIONS


class Push(NamedTuple):
    state: tuple
    moves: tuple
    distance: int


def walk_paths(env, player, boxes):
    """
    Shortest walks without moving any box.
    """

    paths = {player: ()}
    queue = deque([player])
    
    while queue:
        r, c = pos = queue.popleft()
    
        for action, (dr, dc) in ACTIONS.items():
            dest = r + dr, c + dc
    
            if dest not in paths and dest not in boxes and not env.is_wall(dest):
                paths[dest] = paths[pos] + (action,)
                queue.append(dest)
                
    return paths


def reverse_distances(env, goal):
    
    distances = {goal: 0}
    queue = deque([goal])
    
    while queue:
        r, c = pos = queue.popleft()
        
        for dr, dc in ACTIONS.values():
            prev = r + dr, c + dc
            
            if (prev not in distances and not env.is_wall(prev)
                    and not env.is_wall((r + 2 * dr, c + 2 * dc))):
                
                distances[prev] = distances[pos] + 1
                queue.append(prev)
                
    return distances


class Board:
    def __init__(self, env):
        self.env = copy(env)  # reset() replaces the level's walls and goals
        self.start = (env.player, frozenset(env.boxes))
        self.goals = frozenset(env.goals)
        self.maps = [reverse_distances(env, goal) for goal in sorted(env.goals)]
        self.distance = lru_cache(maxsize=16384)(self._distance)
        self.options = lru_cache(maxsize=4096)(self._options)


    def _distance(self, boxes):
        # Minimum distinct goal assignment, ignoring interactions between boxes.
        # For many crates use a cheaper lower bound to avoid exponential memory.
        
        if len(boxes) > 10:
        
            return sum(min(m.get(box, inf) for m in self.maps) for box in boxes)
        
        costs = {0: 0}
        
        for box in sorted(boxes):
            new = {}
            
            for i, distances in enumerate(self.maps):
                if box not in distances:
                    continue
                bit = 1 << i
            
                for mask, cost in costs.items():
                    if not mask & bit:
                        next_mask = mask | bit
                        new[next_mask] = min(new.get(next_mask, inf), cost + distances[box])
            
            costs = new
            
        return costs.get((1 << len(boxes)) - 1, inf)
    
    
    def _options(self, state):
        
        player, boxes = state
        paths = walk_paths(self.env, player, boxes)
        before = self.distance(boxes)
        pushes, features = [], []
        
        for box in sorted(boxes):
            r, c = box
        
            for action, (dr, dc) in ACTIONS.items():
                support = r - dr, c - dc
                dest = r + dr, c + dc
        
                if support not in paths or dest in boxes or self.env.is_wall(dest):
                    continue
        
                moved = (boxes - {box}) | {dest}
                after = self.distance(moved)
        
                if after == inf or frozen_block(self.env, moved, dest):
                    continue
        
                moves = paths[support] + (action,)
                pushes.append(Push((box, moved), moves, after))
                neighbors = [(dest[0] + x, dest[1] + y) for x, y in ACTIONS.values()]
                ahead = r + 2 * dr, c + 2 * dc
        
                features.append([
                    np.clip(before - after, -2, 2), dest in self.goals, box in self.goals,
                    len(moved & self.goals) / len(boxes), after / len(boxes) / 5,
                    min(len(moves), 20) / 20, len(moves) == 1, moved == self.goals,
                    self.env.is_wall(ahead), ahead in moved, ahead in self.goals,
                    sum(self.env.is_wall(p) for p in neighbors) / 4,
                    sum(p in moved for p in neighbors) / 4,
                    min(m.get(dest, inf) for m in self.maps) / 5,
                ])
                
        return pushes, np.asarray(features, dtype=np.float32).reshape(-1, 14)
