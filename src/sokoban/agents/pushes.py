from collections import Counter, deque
import torch

from .model import DEVICE
from ..game.board import Board


@torch.no_grad()
def scores(model, features):
    return model(torch.as_tensor(features, device=DEVICE)).cpu().tolist()


def greedy_push(model, board, state, visits):
    
    pushes, features = board.options(state)
    
    if not pushes:
        return None
    
    values = scores(model, features)
    index = max(range(len(pushes)), key=lambda i: values[i] - 3 * visits[pushes[i].state])
    
    return pushes[index]


class PushController:
    """
    Translate a chosen push to executable player actions for one episode.
    """

    def __init__(self, model, env):
        self.board = Board(env)
        self.model = model
        self.visits = Counter()
        self.moves = deque()


    def action(self, env):
        
        if not self.moves:
        
            state = (env.player, frozenset(env.boxes))
            self.visits[state] += 1
            push = greedy_push(self.model, self.board, state, self.visits)
            
            if push is not None:
                self.moves.extend(push.moves)
                
        return self.moves.popleft() if self.moves else None
