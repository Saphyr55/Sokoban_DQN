from __future__ import annotations
from collections import deque
from ..game.environment import ACTIONS, SokobanEnv


def bfs_plan(env: SokobanEnv, max_states=100_000) -> list[int] | None:
    """
    Return a shortest plan, or None if exhausted or over the state budget.
    """

    start = (env.player, tuple(sorted(env.boxes)))
    queue = deque([start])
    previous: dict[tuple, tuple[tuple | None, int | None]] = {start: (None, None)}
    end_state = None

    while queue:
        if len(previous) > max_states:
            return None
        
        player, box_tuple = queue.popleft()
        boxes = set(box_tuple)
        state = (player, box_tuple)
        
        if boxes == env.goals:
            end_state = state
            break

        for action, (dr, dc) in ACTIONS.items():
        
            nr, nc = player[0] + dr, player[1] + dc
            nxt_player = (nr, nc)
        
            if env.is_wall(nxt_player):
                continue

            next_boxes = set(boxes)
        
            if nxt_player in boxes:
                box_next = (nr + dr, nc + dc)
        
                if env.is_wall(box_next) or box_next in boxes:
                    continue
        
                if not env.box_can_reach_goal(box_next):
                    continue
        
                next_boxes.remove(nxt_player)
                next_boxes.add(box_next)

            next_state = (nxt_player, tuple(sorted(next_boxes)))
        
            if next_state not in previous:
                previous[next_state] = (state, action)
                queue.append(next_state)

    if end_state is None:
        return None

    actions = []
    cursor = end_state

    while previous[cursor][0] is not None:
        parent, action = previous[cursor]
        actions.append(action)
        cursor = parent

    return list(reversed(actions))
